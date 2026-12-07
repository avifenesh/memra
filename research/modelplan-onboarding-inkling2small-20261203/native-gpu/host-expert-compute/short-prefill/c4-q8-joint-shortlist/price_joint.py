"""Reprice the fastest verified four-user kernel schedule on its actual stage dependencies."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"c4-q8-scaling"))
from route_budget import digest, load, price_window
from expert_windows import events,layers


def price():
    verified=load(HERE/"c4-activity-verified.json")
    report=load(HERE/"c4-joint-shortlist.json")
    assert all(v["measured_quality_preserved"] for v in report["quality"].values())
    assert verified["report_sha256"]==digest(HERE/"c4-joint-shortlist.json")
    raw=gzip.decompress((HERE/"c4-timed-windows.tsv.gz").read_bytes())
    assert sha256(raw).hexdigest()==load(HERE/"c4-timed-windows-source.json")["extracted"]
    history=events(raw)
    calibration=load(HERE.parent/"c4-q8-scaling/measured-limits.json")
    rates={k:calibration["rates_GB_s"][k] for k in ("registered_host_copy_replay","pcie_line_rate")}
    arms={}
    for s in report["activity"]["steps"]:
        subset=[r for r in history if s["start_ns"]<=r[0]<s["end_ns"]]
        region=dict(layers=layers(subset,4))
        arms.setdefault(s["arm"],[]).append(price_window(s,region,history,rates))
    ceilings={}
    for arm,positions in arms.items():
        assert len(positions)==2
        ceilings[arm]={key:4000/mean(p["optimistic_step_ms"][key] for p in positions)
                       for key in positions[0]["optimistic_step_ms"]}
        ceilings[arm]["kernels_only"]=4000/mean(p["kernel_only_ms"] for p in positions)
    return dict(checkpoint=report["checkpoint"],trace_sha256=verified["trace_sha256"],rates_GB_s=rates,
                windows=arms,conditional_aggregate_tok_s=ceilings,
                scope="Two captured short-context steps per arm on identical inputs. Current route bytes and observed kernel "
                "durations retained. Each layer's copies can fully overlap its expert work; the remaining kernels run in order. "
                "The copy prices use either observed CUDA service, measured pinned bandwidth or encoded link rate. "
                "Real CPU submission, gathers, idle time and additional bandwidth contention are omitted.")


if __name__=="__main__":
    print(json.dumps(price(),indent=2))
