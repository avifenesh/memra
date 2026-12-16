"""Qwen4, one request at a time. Use a fresh process for every configuration."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time
import urllib.request
import urllib.error

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Exl:
    def __init__(self, a):
        import torch
        from exllamav3 import Cache, CacheLayer_quant, Config, Generator, Model
        from exllamav3 import Tokenizer
        from exllamav3.version import __version__

        cfg = Config.from_directory(str(a.model))
        cfg.infer_params.ngram_stream_from_disk = not a.ram
        self.tok = Tokenizer.from_config(cfg)
        model = Model.from_config(cfg)
        draft = Model.from_config(cfg, component="mtp") if a.draft else None
        opts = dict(max_num_tokens=a.context, max_history=max(a.draft, 4) if draft else 0,
                    max_batch_size=1)
        if a.kv == 8:
            opts.update(layer_type=CacheLayer_quant, k_bits=8, v_bits=8)
        cache = Cache(model, **opts)
        dcache = Cache(draft, **opts) if draft else None
        load = dict(device="cuda:0", progressbar=False, max_chunk_size=a.chunk, max_batch_size=1)
        if draft and not draft.caps.get("load_with_target"):
            draft.load(**load)
        model.load(draft_model=draft, **load)
        self.gen = Generator(model=model, cache=cache, tokenizer=self.tok, draft_model=draft,
                             draft_cache=dcache, num_draft_tokens=a.draft, max_batch_size=1,
                             max_chunk_size=a.chunk, sparse_draft_head=a.sparse)
        blocks = [b for b in model.modules if b.key.startswith("model.language_model.layers.") and ".ple" not in b.key]
        self.meta = dict(gpu=torch.cuda.get_device_name(), version=__version__, torch=str(torch.__version__),
                         loaded_gib=torch.cuda.memory_allocated()/2**30,
                         fused=sum(bool(getattr(b.modules[-1], "support_fused", False)) for b in blocks))

    def request(self, case, logits=False):
        import torch
        from exllamav3 import Job
        from exllamav3.generator.sampler import GreedySampler

        tokens = torch.tensor([case["ids"]], dtype=torch.long)
        sampler = GreedySampler()
        if logits:
            # The sampler masks the 243 non-token rows in place. The BF16
            # panel covers the entire LM head; preserve the pre-sampling logits.
            sample = sampler.forward
            def preserve(raw, *args, **kwargs):
                return sample(raw.clone(), *args, **kwargs)
            sampler.forward = preserve
        job = Job(input_ids=tokens, sampler=sampler, max_new_tokens=case["limit"],
                  stop_conditions=[] if logits else [248046, 248044],
                  cache_salt=case["name"], return_logits=logits)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        self.gen.enqueue(job)
        first = last = None
        while self.gen.num_remaining_jobs():
            for r in self.gen.iterate():
                if r["stage"] == "error":
                    raise r["error"]
                if r.get("text") and first is None:
                    first = time.perf_counter()
                if r["eos"]:
                    last = r
        torch.cuda.synchronize()
        end = time.perf_counter()
        if last["prompt_tokens"] != len(case["ids"]):
            raise RuntimeError("input truncated")
        if logits:
            return last["logits"].flatten().float().cpu().numpy()
        return dict(text=last["full_completion"], n=last["new_tokens"], finish=last["eos_reason"],
                    cached=last["cached_tokens"], ttft_s=first-t0 if first else None, wall_s=end-t0,
                    decode_s=last["time_generate"], prefill_s=last["time_prefill"],
                    accepted=last.get("accepted_draft_tokens"), rejected=last.get("rejected_draft_tokens"),
                    peak_gib=torch.cuda.max_memory_allocated()/2**30, reserved_gib=torch.cuda.max_memory_reserved()/2**30)


class Http:
    def __init__(self, a):
        self.a = a
        self.meta = dict(server=a.base, model=a.alias)

    def post(self, route, body):
        req = urllib.request.Request(self.a.base + route, json.dumps(body).encode(), {"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=180)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"{exc.code}: {exc.read(500)!r}") from exc

    def request(self, case, logits=False):
        if logits:
            body = dict(prompt=case["ids"], n_predict=1, temperature=0, cache_prompt=False,
                        n_probs=248320, post_sampling_probs=False)
            with self.post("/completion", body) as f:
                probs = json.load(f)["completion_probabilities"][0]["top_logprobs"]
            scores = np.full(248320, -np.inf)
            for item in probs:
                scores[item["id"]] = item["logprob"]
            return scores
        body = dict(model=self.a.alias, max_tokens=case["limit"], temperature=0, stream=True,
                    stream_options={"include_usage": True}, stop=["<|im_end|>", "<|endoftext|>"])
        if self.a.http == "memra":
            route = "/v1/completions"
            body["prompt_ids"] = case["ids"]
            body["cache_salt"] = sha(case["name"].encode())
        elif self.a.http == "chat":
            route = "/v1/chat/completions"
            body.update(messages=[dict(role="user", content=case["user"])], reasoning_effort="none",
                        chat_template_kwargs={"enable_thinking": False})
        else:
            route = "/v1/completions"
            body["prompt"] = case["ids"] if self.a.http == "ids" else case["rendered"]
            body["cache_prompt"] = False
        t0 = time.perf_counter()
        first = finish = None
        usage, text, reasoning, timings = {}, [], [], {}
        with self.post(route, body) as resp:
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    break
                packet = json.loads(data)
                if "error" in packet:
                    raise RuntimeError(packet["error"])
                usage = packet.get("usage") or usage
                timings = packet.get("timings") or timings
                for c in packet.get("choices", []):
                    d = c.get("delta") or {}
                    piece = c.get("text") or d.get("content") or ""
                    reasoning.append(d.get("reasoning") or d.get("reasoning_content") or "")
                    if piece and first is None:
                        first = time.perf_counter()
                    text.append(piece)
                    finish = c.get("finish_reason") or finish
        end = time.perf_counter()
        if any(reasoning):
            raise RuntimeError("unexpected reasoning in reasoning-off comparison")
        if self.a.http in ("ids", "memra") and usage.get("prompt_tokens") != len(case["ids"]):
            raise RuntimeError(f"unverified prompt length for {case['name']}: {usage}")
        return dict(text="".join(text), n=usage.get("completion_tokens"), finish=finish, wall_s=end-t0,
                    ttft_s=first-t0 if first else None, reported_prompt=usage.get("prompt_tokens"),
                    cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    server_timings=timings, decode_s=end-first if first else None)


def prepare(a):
    import sys
    from exllamav3 import Config, Tokenizer
    from drinkme.exl3_stream import _load_qwen4_chat_encoder

    if sha((a.model/"encoding_qwen4.py").read_bytes()) != "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7":
        sys.exit("unknown chat encoder revision")
    tok = Tokenizer.from_config(Config.from_directory(str(a.model)))
    enc = _load_qwen4_chat_encoder(str(a.model), tok)
    cases = []

    def add(name, kind, user, limit, answer=None):
        msgs = [dict(role="user", content=user)]
        kw = dict(reasoning_effort="off", add_generation_prompt=True)
        rendered = enc.render_string(msgs, **kw)
        ids = enc.render_tokens(msgs, **kw)
        if ids.count(248046) != 2 or not rendered.endswith("<think></think>"):
            raise ValueError(name)
        cases.append(dict(name=name, kind=kind, user=user, rendered=rendered, ids=ids, limit=limit, answer=answer))

    add("stop", "warm", "Reply with just the digit 7.", 24, "7")
    add("warm", "warm", "Explain why leaves change color in autumn.", 80)
    prompts = [
        ("queue", "Implement an asynchronous bounded queue with backpressure in Python. Include cancellation handling and two tests."),
        ("archive", "Write a 350-word scene about an archivist finding a railway timetable with an impossible departure time."),
        ("rust", "Write a streaming CSV parser in Rust with a quoted-field state machine. Explain how it handles multiline fields."),
        ("json", "Return JSON only: an array of 20 fictional train departures with station, time, platform and destination."),
        ("he", "הסבר בעברית בכשלוש מאות מילים איך מתקן התפלה פועל ואיך מחזירים חלק מהאנרגיה שהושקעה בתהליך."),
        ("ops", "A canary deployment doubled p99 latency without changing CPU utilization. Write a detailed investigation plan with rollback criteria."),
        ("ru", "Напишите научно-популярный текст на 300 слов о том, как ледяные керны помогают изучать климат прошлого."),
        ("sql", "Write PostgreSQL queries for monthly cohort retention from events(user_id, ts). Include the schema and sample rows."),
    ]
    for rep in range(2):
        for name, text in prompts[::1 if not rep else -1]:
            add(f"{name}-{rep}", "speed", text, 192)
    for row in json.loads((a.inputs/"questions.json").read_text()):
        add(f"{row['group']}:{row['key']}", "quality", row["text"], row["limit"], row["answer"])
    add("mod5", "live", "Sum all positive integers n <= 100 such that n^2 + 1 is divisible by 5. Reply with the integer only.", 96, "2000")
    add("py", "live", "Write a Python merge_intervals function and assert merge_intervals([[1,3],[2,6],[8,10]]) == [[1,6],[8,10]].", 420)
    add("hebrew", "live", "הסבר בעברית בשלושה משפטים מהו זיכרון מטמון.", 300)
    for size in (3000, 14500, 31000, 62000, 122000):
        lines = []
        for k in range(size // 8):
            lines.append(f"Record {k}: depot {sha(str(k).encode())[:8]} checked in.\n")
        text = "".join(lines)
        text = tok.decode(tok.encode(text, add_bos=False)[:, :size])[0]
        mid = text.find("\n", len(text)//2)
        text = text[:mid] + "\nThe only violet parcel has code VX-734921.\n" + text[mid:]
        add(f"retrieve-{size}", "long", text + "\nGive only the code of the violet parcel.", 32, "VX-734921")
    (a.inputs/"cases.json").write_text(json.dumps(cases, ensure_ascii=False))
    print(len(cases), "cases; input lengths:", [len(c["ids"]) for c in cases[-5:]])


def score(case, text):
    if case["answer"] is None:
        return None
    value = text.strip()
    if case["name"].startswith(("nemo-gsm8k:", "qwen-gates-he-math:")):
        match = re.search(r"(?:Answer|תשובה סופית)\s*:\s*(-?[\d,]+(?:\.\d+)?)\.?\s*$", value, re.I)
        return bool(match and match[1].replace(",", "") == case["answer"])
    return value == case["answer"]


def cases_for(tasks, root):
    for c in json.loads((root/"cases.json").read_text()):
        if c["kind"] == "live" and "extended" in tasks:
            c["limit"] = {"mod5": 1536, "py": 1536}.get(c["name"], c["limit"])
            yield c
        elif c["kind"] == "warm" or c["kind"] in tasks or (
            "math" in tasks and c["name"].startswith(("nemo-gsm8k:", "qwen-gates-he-math:"))
        ):
            yield c


def content(case, text):
    if case["kind"] == "long":
        return {"retrieved": re.findall(r"\bVX-\d+\b", text) == [case["answer"]]}
    if case["name"] == "mod5":
        numbers = re.findall(r"(?<!\d)\d[\d,]*", text)
        return {"last_number_correct": bool(numbers and numbers[-1].replace(",", "") == case["answer"])}
    return {}


def choices(a, engine, emit):
    """Score the next-token letter independently of response formatting."""
    rows = [c for c in json.loads((a.inputs/"cases.json").read_text())
            if c["name"].startswith(("nemo-gmmlu_he:", "nemo-mmlu_prox:"))]
    raw = np.memmap(a.choice_dump, dtype="<f4", mode="r") if a.choice_dump else None
    if raw is not None:
        raw = raw.reshape(len(rows), 248320)
    for i, c in enumerate(rows):
        labels = re.findall(r"^([A-J])\. ", c["user"], re.M)
        if labels != list("ABCDEFGHIJ"[:len(labels)]) or c["answer"] not in labels:
            raise ValueError(c["name"])
        x = raw[i] if raw is not None else engine.request(dict(c, name="choice:"+c["name"], limit=1), logits=True)
        # Pinned Qwen4 tokenizer: A..J are the single tokens 32..41.
        scores = x[32:32+len(labels)].astype(float)
        if not np.isfinite(scores).all():
            raise ValueError("missing answer logits")
        letter = labels[int(scores.argmax())]
        emit(dict(kind="choice", name=c["name"], letter=letter, scores=scores.tolist(),
                  correct=letter == c["answer"], input_sha256=sha(np.asarray(c["ids"], "<i4").tobytes())))


def panel(a, engine, emit):
    p = dict(np.load(a.inputs/"panel.npz", allow_pickle=False))
    v = int(p["vocab"])
    raw = np.memmap(a.dump, dtype="<f4", mode="r") if a.dump else None
    if raw is not None and len(raw) != len(p["top"])*v:
        raise ValueError("incomplete logits dump")
    for i, top in enumerate(p["top"]):
        lo, hi = p["offsets"][i:i+2]
        tokens = p["tokens"][lo:hi]
        x = raw[i*v:(i+1)*v] if raw is not None else engine.request(
            dict(ids=tokens.tolist(), limit=1, name=f"p{i}"), logits=True)
        if len(x) != v or not np.isfinite(x).all():
            raise ValueError(f"invalid or incomplete logits at row {i}, {np.isfinite(x).sum()} finite")
        x = x.astype(np.float64)
        x -= x.max()
        x -= np.log(np.exp(x).sum())
        lo, hi = p["starts"][i:i+2]
        lp = p["lp"][lo:hi].astype(np.float64)
        lq = x[p["ids"][lo:hi]]
        prob = np.exp(lp)
        kl = float(prob @ (lp-lq))
        ptail = max(0., 1-prob.sum())
        qtail = max(1e-15, 1-np.exp(lq).sum())
        emit(dict(kind="panel", index=i, domain=str(p["labels"][i]), chunk=int(p["chunk"][i]),
                  kl_kept=kl, kl_tail=kl + (ptail*math.log(ptail/qtail) if ptail else 0),
                  top1=bool(x.argmax() == top)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--model", type=Path)
    p.add_argument("--base")
    p.add_argument("--alias", default="qwen4")
    p.add_argument("--http", default="ids", choices=["ids", "memra", "text", "chat"])
    p.add_argument("--dump", type=Path)
    p.add_argument("--choice-dump", type=Path)
    p.add_argument("--draft", type=int, default=0)
    p.add_argument("--sparse", type=int, default=0)
    p.add_argument("--kv", type=int, choices=[8, 16], default=16)
    p.add_argument("--chunk", type=int, default=1024)
    p.add_argument("--context", type=int, default=16384)
    p.add_argument("--ram", action="store_true")
    p.add_argument("--tasks", default="speed,quality,live,long")
    a = p.parse_args()
    if a.prepare:
        return prepare(a)
    with a.output.open("x") as out:
        def emit(row):
            print(json.dumps(row, ensure_ascii=False, default=str, allow_nan=False), file=out, flush=True)
        t0 = time.perf_counter()
        engine = None if a.dump or a.choice_dump else Http(a) if a.base else Exl(a)
        emit(dict(kind="config", args=vars(a), meta=engine.meta if engine else {}, load_s=time.perf_counter()-t0))
        tasks = a.tasks.split(",")
        speeds = []
        if engine is not None:
            for c in cases_for(tasks, a.inputs):
                if len(c["ids"]) + c["limit"] + 16 > a.context:
                    continue
                r = engine.request(c)
                r.update(kind=c["kind"], name=c["name"], prompt=len(c["ids"]), limit=c["limit"],
                          input_sha256=sha(np.asarray(c["ids"], "<i4").tobytes()),
                          correct=score(c, r["text"]), **content(c, r["text"]))
                if a.base:
                    r["length_match"] = r["reported_prompt"] == len(c["ids"])
                emit(r)
                if c["name"] == "stop" and (not r["correct"] or r["finish"] not in ("stop", "stop_token", "eos")):
                    raise RuntimeError(f"chat gate failed: {r}")
                if c["kind"] == "speed" and r["n"] == c["limit"]:
                    speeds.append(r["n"]/r["wall_s"])
                if c["kind"] in ("long", "live"):
                    print(c["name"], r["correct"], r["text"][:80], flush=True)
        if speeds:
            print("full length", len(speeds), "wall tok/s", round(statistics.geometric_mean(speeds), 2), flush=True)
        if a.choice_dump or "choice" in tasks:
            choices(a, engine, emit)
        if a.dump or "panel" in tasks:
            panel(a, engine, emit)
        emit(dict(kind="complete"))


if __name__ == "__main__":
    main()
