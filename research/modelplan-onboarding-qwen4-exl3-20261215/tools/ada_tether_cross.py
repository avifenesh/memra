"""Replay the original 14-request suite with one target, binary and prompt history."""
import json
import os
from pathlib import Path
from statistics import geometric_mean, mean
import subprocess
import sys


def load(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def plain(binary, ck, out, suite, warm):
    from tokenizers import Tokenizer
    from transformers.utils.chat_template_utils import _compile_jinja_template

    tok = Tokenizer.from_file(str(ck / "tokenizer.json"))
    render = _compile_jinja_template((ck / "chat_template.jinja").read_text()).render
    with (out / "plain.log").open("x") as err, (out / "plain.jsonl").open("x") as raw, \
            (out / "inputs.jsonl").open("x") as inp, subprocess.Popen(
                [binary, ck, "0", "128"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, stderr=err) as proc:
        def send(case):
            line = json.dumps(case) + "\n"
            inp.write(line)
            proc.stdin.write(line)
            proc.stdin.flush()
            result = proc.stdout.readline()
            raw.write(result)
            row = json.loads(result)
            assert row["name"] == case["name"] and row["prompt"] == len(case["ids"])
            return row
        try:
            config = proc.stdout.readline()
            raw.write(config)
            assert json.loads(config)["depth"] == 0
            for case in warm:
                send(case)
            for item in suite["cases"]:
                turns = item.get("user_turns", [None])
                messages = list(item.get("messages", []))
                for i, text in enumerate(turns):
                    name = item["id"]
                    if text is not None:
                        messages.append(dict(role="user", content=text))
                        name += f"_t{i+1}"
                    prompt = render(messages=messages, add_generation_prompt=True, enable_thinking=False)
                    ids = tok.encode(prompt, add_special_tokens=False).ids
                    assert ids[-2:] == [248068, 248069]
                    if not i:
                        assert len(ids) == suite["lengths"][name], name
                    row = send(dict(name=name, kind="suite", ids=ids, limit=item["max_tokens"]))
                    messages.append(dict(role="assistant", content=tok.decode(row["tokens"], skip_special_tokens=False)))
        finally:
            proc.stdin.close()
        assert proc.wait() == 0


def compare(out, name):
    plain_cfg, *control = load(out / "plain.jsonl")
    cfg, *rows = load(out / f"{name}.jsonl")
    assert all(cfg[k] == plain_cfg[k] for k in ("chunk", "tf32_override", "seams", "tokens_in_vocab", "exl3_trunk_bf16"))
    assert cfg["depth"] == int(name[-1]) and cfg["drafter"] == ("mtp" if name.startswith("mtp") else "tether-v4")
    data = []
    for x, y, req in zip(control, rows, load(out / "inputs.jsonl"), strict=True):
        assert x["name"] == req["name"] and x["prompt"] == len(req["ids"])
        for k in ("tokens", "stop", "processed", "name", "prompt", "kind"):
            assert x[k] == y[k], (name, x["name"], k)
        if y["kind"] != "suite":
            continue
        s = y["spec"]
        assert s["rounds"] == sum(s["accept_hist"])
        assert s["accepted"] == sum(i*n for i,n in enumerate(s["accept_hist"]))
        assert s["accepted"] <= s["drafted"] <= s["rounds"] * cfg["depth"]
        assert s["round_wall_ms"][-1][0] == y["processed"]
        n = s["rounds"]
        data.append(dict(name=y["name"], prompt=y["prompt"], emitted=y["processed"],
                         decode=(y["processed"]-1)/(y["wall_s"]-s["first_token_ms"]/1000),
                         rounds=n, yield_per_round=1+s["accepted"]/n,
                         draft_ms=(s["draft_ms"]-s["draft_prefill_ms"])/n, verify_ms=s["verify_ms"]/n))
    assert len(data) == 14
    (out / f"{name}.summary.json").write_text(json.dumps(data, indent=2)+"\n")
    print(name, "matched", len(rows), "decode", round(geometric_mean(x["decode"] for x in data),3),
          "mean cycle yield", round(mean(x["yield_per_round"] for x in data),4), flush=True)


if __name__ == "__main__":
    binary, ck, tether, out = map(Path, sys.argv[1:5])
    suite = json.loads(Path("historical-tether-suite.json").read_text())
    warm = load(Path("warmed/speed.jsonl"))[:10]
    assert all(r["kind"] == "warm" for r in warm)
    plain(binary.resolve(), ck, out, suite, warm)
    for name in ("tether3", "mtp3", "mtp2", "tether2"):
        args = ["--tether", tether] if name.startswith("tether") else []
        with (out / "inputs.jsonl").open() as inp, (out / f"{name}.jsonl").open("x") as raw, \
                (out / f"{name}.log").open("x") as err:
            subprocess.run([binary.resolve(), ck, name[-1], "128", *args], stdin=inp, stdout=raw, stderr=err, check=True)
        compare(out, name)
