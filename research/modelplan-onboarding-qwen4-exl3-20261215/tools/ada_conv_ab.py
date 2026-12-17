"""Interleave exact GDN history retention + causal convolution against the original chain."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
import statistics as st
import subprocess
import time

from ada_graph_admission import counters, elapsed, inputs, read, require, same_path


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def schedule(data, rep):
    short, history, _, _ = data
    # Prime all histories and both kernel paths. Count paired requests only.
    for i, req in enumerate(short[:10]+history):
        yield dict(req, kind="warm", cutoff=0.35, verify_conv=bool((i+rep) % 2))
    for panel in ((history, short[10:]) if rep % 2 else (short[10:], history)):
        for i,req in enumerate(panel):
            flip = int(req["name"].endswith("-1")) if req["kind"] == "speed" else i%2
            first = bool((flip+rep)%2)
            for active in (first, not first):
                yield dict(req, cutoff=0.35, verify_conv=active)


def kernel(out):
    lines = (out/"kernel.log").read_text().splitlines()
    obs = defaultdict(list)
    for t in range(2,10):
        require(lines.count(f"width={t} output=exact before=exact raw=exact roll=exact")==1, "kernel parity")
        times = [line for line in lines if line.startswith(f"width={t} rep=")]
        require(len(times)==10, "width timing coverage")
        for i,line in enumerate(times):
            rep, on = 1+i//2, (i//2+i%2)%2==1
            m = re.fullmatch(fr"width={t} rep={rep} fused={str(on).lower()} iterations=600 us=(\S+)", line)
            require(m and math.isfinite(float(m[1])) and float(m[1])>0, "order or duration")
            obs[t,on].append(float(m[1]))
    return {str(t):dict(original_us=st.median(obs[t,False]), fused_us=st.median(obs[t,True]),
                        repeats=5) for t in range(2,10)}


def rewind(out):
    result = {}
    pattern = [(t,k) for t in range(2,10) for k in range(1,t+1)] + [(2,2)]
    expected = [(r,t,k) for r,(t,k) in enumerate(pattern) for _ in range(k)]
    for mt in (1,0):
        for label in ("original","fused"):
            path = out/"replay"/f"rewind-bit-replay-{label}-mt{mt}.tsv"
            lines = path.read_text().splitlines()
            require(any(f"gdnmt={mt}" in s for s in lines) and lines[-1].endswith("pass=true"), str(path))
            require([s for s in lines if s.startswith("# verify_conv_launches=")] ==
                    (["# verify_conv_launches=1350"] if label=="fused" else []), "real conv dispatch")
            rows = [s for s in lines if s[:1].isdigit()]
            require(rows == [f"{r}\t{t}\t{k}\t{i}\ttrue" for i,(r,t,k) in enumerate(expected)],
                    "rewind replay")
            result[path.name] = digest(path)
    return result


def parse(raw, plan, data, arm):
    cfg, *rows = read(raw)
    short, history, refs, traces = data
    tether = arm == "tether"
    depth = 4 if tether else 3
    require(cfg["depth"] == depth and cfg["chunk"] == 128 and cfg["exl3_trunk_bf16"]
            and cfg["seams"] == "kvq,idxq=q8,trunkw8=0,graph=0" and cfg["tf32_override"] is None
            and cfg["drafter"] == ("tether-v4" if tether else "mtp")
            and cfg["mtp_loaded"] is (not tether) and cfg["mtp_defer"] is False
            and cfg["tokens_in_vocab"] == 248077 and cfg["draft_width"] == 248320
            and cfg["target_pool_bytes"]["used"] == (20291052168 if tether else 21014973064)
            and cfg["loaded_pool_bytes"]["used"] == (21078181128 if tether else 21014973064), "configuration")
    require(len(plan) == len(rows) == 84, "measurement coverage")
    groups = defaultdict(dict)
    for req, row in zip(plan, rows, strict=True):
        name, s = req["name"],row["spec"]
        require(all(row[k] == refs[name][k] for k in ("name","prompt","processed","tokens","stop"))
                and row["kind"] == req["kind"] and row["prompt"] == len(req["ids"])
                and row["capacity"] == row["prompt"] + req["limit"] + depth + 4, name)
        require(not s["adaptive"] and s["fixed_cost"] is None and math.isclose(s["cutoff"],0.35,abs_tol=1e-6)
                and not any(s.get(k) for k in ("draft_graph","draft_graph_rounds","audit_graph")), "admission")
        count = 30 * (s["rounds"] - s["zero_draft_rounds"])
        require(s["verify_conv_launches"] == (count if req["verify_conv"] else None), "inactive or unexpected kernel")
        if req["kind"] == "warm":
            continue
        require(count > 0, "no multirow verification")
        # Reuse the frozen guard and path reconstruction checks. This build
        # predates draft graph instrumentation and contains no graph arm.
        counters(dict(row,spec=dict(s,draft_graph=False,draft_graph_rounds=0)), depth,
                 traces[name[:-1]] if tether and row["kind"]=="speed" else None)
        group = groups[row["kind"],req["verify_conv"]]
        require(name not in group, "duplicate timed row")
        group[name] = row
    for panel, cases in (("speed",short[10:]),("suite",history)):
        a,b = (groups[panel,on] for on in (False,True))
        require(a.keys()==b.keys()=={r["name"] for r in cases}, "incomplete pairs")
        for name in a:
            same_path(a[name],b[name])
    return groups


def measure(group):
    rows = list(group.values())
    def total(k):
        return sum(x["spec"][k] for x in rows)
    n = total("rounds")
    return dict(decode=st.geometric_mean((x["processed"]-1)/elapsed(x) for x in rows),
                wall=st.geometric_mean(x["processed"]/x["wall_s"] for x in rows),
                first_ms=st.median(x["spec"]["first_token_ms"] for x in rows),
                processed=sum(x["processed"] for x in rows), rounds=n, accepted=total("accepted"),
                drafted=total("drafted"), verified_chunks=n-total("zero_draft_rounds"),
                dispatches=sum(x["spec"]["verify_conv_launches"] or 0 for x in rows),
                peak_bytes=max(x["request_pool_bytes"]["peak_used"] for x in rows),
                **{k:total(k)/n for k in ("verify_ms","chain_ms","replay_ms","rewind_ms")})


def compare(groups, bootstrap):
    summary = {}
    for (arm,panel,active), left in groups.items():
        if active:
            continue
        right = groups[arm,panel,True]
        times = [[measure(group)["decode"] for group in rows] for rows in (left,right)]
        spreads = [(max(v)-min(v))/st.median(v) for v in times]
        ratios = [b/a-1 for a,b in zip(*times, strict=True)]
        gain = st.median(ratios)
        cell = dict(n=len(ratios), spreads=spreads, gains=ratios, median_gain=gain,
                    median_decode=list(map(st.median,times)),
                    escalate=max(spreads)>0.005 or abs(gain)<=2*math.hypot(*spreads))
        summary[f"{arm}:{panel}"] = cell
        if not bootstrap:
            continue
        def costs(x):
            return dict(decode=elapsed(x),wall=x["wall_s"],verify=x["spec"]["verify_ms"])
        paired = defaultdict(lambda:defaultdict(list))
        for a,b in zip(left,right,strict=True):
            for name in a:
                base = name.rsplit("-",1)[0] if panel == "speed" else (
                    name.split("_t")[0] if name.startswith("multiturn_") else name)
                for key,value in costs(a[name]).items():
                    paired[key][base].append(math.log(value/costs(b[name])[key]))
        for k,values in paired.items():
            x = [st.mean(values[name]) for name in sorted(values)]
            n = len(x)
            require(n == (8 if panel=="speed" else 12), "prompt clusters")
            rng = Random(1216)
            draws = sorted(sum(rng.choices(x,k=n))/n for _ in range(20000))
            cell[k+"_rate"] = dict(clusters=n,gain_pct=100*math.expm1(st.mean(x)),
                                  ci95_pct=[100*math.expm1(draws[j]) for j in (499,19499)])
    return summary


def main():
    p = argparse.ArgumentParser()
    for field in ("root","binary","model","tether","out"):
        p.add_argument(field,type=Path)
    p.add_argument("--recheck",action="store_true")
    a = p.parse_args()
    data = inputs(a.root)
    results = dict(micro=kernel(a.out), rewind=rewind(a.out), launches={})
    groups = defaultdict(list)
    needed = {"tether","mtp"}
    for rep in range(5):
        for arm in (("mtp","tether") if rep%2 else ("tether","mtp")):
            if arm not in needed:
                continue
            plan = list(schedule(data,rep))
            name = f"{rep}-{arm}"
            src,raw,log,timing = (a.out/f"{name}.{s}" for s in ("input.jsonl","jsonl","log","time.json"))
            if not a.recheck:
                cmd = [a.binary.resolve(),a.model,"4" if arm=="tether" else "3","128"]
                if arm=="tether":
                    cmd += ["--tether",a.tether]
                with src.open("x") as f:
                    for req in plan:
                        print(json.dumps(req),file=f)
                start = time.time_ns()
                with src.open("rb") as inp, raw.open("xb") as dst, log.open("xb") as err:
                    subprocess.run(cmd,stdin=inp,stdout=dst,stderr=err,timeout=600,check=True)
                with timing.open("x") as f:
                    json.dump(dict(command=list(map(str,cmd)),start_ns=start,end_ns=time.time_ns()),f)
            require(read(src)==plan,"input schedule")
            info = json.loads(timing.read_bytes())
            require(info["end_ns"]>info["start_ns"], "clock")
            results["launches"][name] = dict(start_ns=info["start_ns"],end_ns=info["end_ns"],
                sha256={f.name:digest(f) for f in (src,raw,log,timing)})
            for (panel,active),batch in parse(raw,plan,data,arm).items():
                series = groups[arm,panel,active]
                if series:
                    for key,row in batch.items():
                        same_path(row,series[0][key])
                series.append(batch)
                print(rep,arm,panel,active,json.dumps(measure(batch)),flush=True)
        if rep==2:
            results["first_three"] = compare(groups,False)
            needed = {k.split(":")[0] for k,r in results["first_three"].items() if r["escalate"]}
            if not needed:
                break
    results["verdict"] = compare(groups,True)
    results["runs"] = {f"{arm}:{panel}:{'fused' if active else 'original'}":[measure(x) for x in series]
                       for (arm,panel,active),series in groups.items()}
    path = a.out/"summary.json"
    if not a.recheck:
        with path.open("x") as f:
            json.dump(results,f,indent=2,allow_nan=False)
    require(results == json.loads(path.read_bytes()), "summary differs")


if __name__ == "__main__":
    main()
