"""Exercise the single-session Tether route against plain HTTP in a GPU lease."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import urllib.request


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def request(url, case, salt, stream, *, disconnect=False, **extra):
    body = dict(model="qwen4", prompt_ids=case["ids"], max_tokens=case["limit"],
                cache_salt=hashlib.sha256(salt.encode()).hexdigest(), temperature=0, stream=stream)
    if stream:
        body["stream_options"] = {"include_usage": True}
    body.update(extra)
    req = urllib.request.Request(url + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    text, finishes, usage = [], [], None
    with urllib.request.urlopen(req, timeout=180) as response:
        if stream:
            def events():
                for line in response:
                    if line.startswith(b"data:"):
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            return
                        yield json.loads(data)
                raise ValueError("incomplete SSE response")
            packets = events()
        else:
            packets = [json.load(response)]
        for packet in packets:
            check("error" not in packet, packet.get("error"))
            usage = packet.get("usage") or usage
            for choice in packet.get("choices", []):
                text.append(choice.get("text") or "")
                if choice.get("finish_reason"):
                    finishes.append(choice["finish_reason"])
                if disconnect and len("".join(text)) >= 12:
                    check(not finishes and not usage, "disconnect missed active stream")
                    return "".join(text)
    check(not disconnect, "stream ended before disconnect")
    check(len(finishes) == 1 and usage and usage["prompt_tokens"] == len(case["ids"]), case["name"])
    n = usage["completion_tokens"]
    check(0 <= n <= body["max_tokens"], usage)
    return dict(text="".join(text), n=n, finish=finishes[0],
                cached=usage["prompt_tokens_details"]["cached_tokens"], spec=usage.get("spec"))


def suite(args, url, depth, cases, reference):
    rows = []
    def run(name, case, stream=True, salt=None, **kwargs):
        row = request(url, case, salt or name, stream, **kwargs)
        spec = row.pop("spec")
        if depth and kwargs.get("temperature", 0) == 0 and kwargs.get("max_tokens", case["limit"]) > 2 and row["n"] >= 2:
            check(spec and 0 < spec["rounds"] <= spec["drafted"] <= depth * spec["rounds"]
                  and 0 <= spec["accepted"] <= spec["drafted"]
                  and spec["acceptance_rate"] == spec["accepted"] / spec["drafted"], (name, spec))
            if row["finish"] == "length":
                check(row["n"] - 1 - spec["accepted"] - spec["rounds"] in (0, 1), (name, row, spec))
        elif not depth or kwargs.get("temperature", 0) or kwargs.get("max_tokens", case["limit"]) < 3:
            check(spec is None, (name, spec))
        result = dict(name=name, stream=stream, **row)
        if depth:
            check(result == reference[len(rows)], (depth, name, result, reference[len(rows)]))
        rows.append(result)
        with (args.out / f"k{depth}.jsonl").open("a") as f:
            receipt = dict(result, spec=spec)
            receipt["text_sha256"] = hashlib.sha256(receipt.pop("text").encode()).hexdigest()
            print(json.dumps(receipt, ensure_ascii=False), file=f)
        return row

    for i, salt in enumerate(["gate-a", "gate-b", "gate-b"]):
        row = run(f"reuse-{i}", cases["stop"], salt=salt)
        check(row["text"].strip() == "7" and row["finish"] == "stop" and (row["cached"] > 0) == (i == 2), row)
    case = cases["queue-0"]
    for budget in (1, 2, 3, 5, 9, 10, 64):
        row = run(f"budget-{budget}", case, max_tokens=budget)
        check(row["n"] == budget and row["finish"] == "length", row)
    buffered = run("buffered", case, stream=False, max_tokens=64)
    check(buffered == row, "buffered and SSE differ")
    prefix = request(url, case, "disconnect", True, disconnect=True, max_tokens=1024)
    recovered = run("after-disconnect", case, salt="disconnect", max_tokens=64)
    check(recovered["cached"] > 0 and recovered["text"] == buffered["text"]
          and recovered["text"].startswith(prefix), "cached resume after disconnect")
    for stream in (True, False):
        stopped = run(f"id-stop-{stream}", case, stream, stop_token_ids=[198], max_tokens=64)
        check(stopped["n"] == 2 and stopped["finish"] == "stop", stopped)
        stopped = run(f"text-stop-{stream}", case, stream, stop=["\n"], max_tokens=64)
        check(stopped["finish"] == "stop" and stopped["n"] < 64, stopped)
    sampled = run("sample", case, temperature=0.7, seed=1215, top_k=8, top_p=1, min_p=0, max_tokens=16)
    check(sampled["n"] > 0, "empty sampled response")
    for name in ("he-0", "archive-0"):
        first = run(name, cases[name], salt=name, max_tokens=80)
        repeated = run(name + "-repeat", cases[name], salt=name, max_tokens=80)
        check(first["cached"] == 0 and repeated["cached"] > 0 and first["text"] == repeated["text"], name)
    for name in ("edge-127", "edge-128", "edge-129", "edge-257", "edge-513", "edge-3049"):
        run(name, cases[name])
    # A raw prompt with no chat header snapshots the whole prefix. Reuse it
    # with one extra token to catch stale residual-ring reads after restore.
    raw = dict(name="raw", ids=list(range(1000, 1256)), limit=32)
    run("raw-prefix", raw, salt="raw")
    suffix = dict(raw, ids=raw["ids"] + [1256])
    warm = run("raw-suffix", suffix, salt="raw")
    cold = run("raw-cold", suffix)
    check(warm["cached"] == 256 and cold["cached"] == 0 and warm["text"] == cold["text"],
          "one-row cache extension mismatch")
    print("depth", depth, "passed", len(rows), "requests", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("server", "model", "draft", "warmed", "edges", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--port", type=int, default=19453)
    args = p.parse_args()
    args.out.mkdir()
    cases = {c["name"]: c for path in (args.warmed, args.edges)
             for c in map(json.loads, path.read_text().splitlines())}
    reference = None
    for depth in (0, 2, 8):
        addr = f"127.0.0.1:{args.port + depth}"
        env = dict(os.environ, MEMRA_MODELS=f"qwen4={args.model.resolve()}", MEMRA_ADDR=addr,
                   MEMRA_Q4E_EXL3_TRUNK="bf16", MEMRA_Q4E_PREFILL_CHUNK="128", MEMRA_Q4E_SESSIONS="1",
                   MEMRA_Q4E_SEAMS="kvq,idxq=q8,trunkw8=0,graph=0", MEMRA_COMPAT="openai")
        for key in ("MEMRA_Q4E_TETHER", "MEMRA_Q4E_TETHER_DEPTH", "NVIDIA_TF32_OVERRIDE"):
            env.pop(key, None)
        if depth:
            env.update(MEMRA_Q4E_TETHER=str(args.draft.resolve()), MEMRA_Q4E_TETHER_DEPTH=str(depth))
        with (args.out / f"k{depth}.log").open("x") as log:
            proc = subprocess.Popen([args.server.resolve()], env=env, stderr=subprocess.STDOUT,
                                    stdout=subprocess.PIPE, text=True)
            loaded = threading.Event()
            def capture():
                for line in proc.stdout:
                    log.write(line)
                    log.flush()
                    if f"listening on http://{addr}" in line:
                        loaded.set()
                loaded.set()
            reader = threading.Thread(target=capture)
            reader.start()
            try:
                check(loaded.wait(300) and proc.poll() is None, log.name)
                mode = "tether-v4" if depth else "none"
                check(f"[q4e-serve] drafter={mode} mtp_loaded=false" in Path(log.name).read_text(),
                      "server did not confirm MTP-free residency")
                rows = suite(args, "http://" + addr, depth, cases, reference)
                if not depth:
                    reference = rows
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=35)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                reader.join()


if __name__ == "__main__":
    main()
