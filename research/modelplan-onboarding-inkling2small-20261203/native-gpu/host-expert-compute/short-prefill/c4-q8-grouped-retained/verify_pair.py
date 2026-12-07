"""Verify a completed pair while later configurations still own the GPU."""
import json
from pathlib import Path
from statistics import median
import sys
import tarfile
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"c4-q8-residual-projections"))
from verify_serving import verify_burst, sha


def inspect(archive, before, after, directory=HERE):
    with tempfile.TemporaryDirectory() as temp, tarfile.open(archive) as t:
        root=Path(temp)
        t.extractall(root,filter="data")
        report=json.loads((root/"report.json").read_bytes())
        pair=report["trials"][after]
        ref_path=HERE.parent/"c4-q8-pinned-retained/c4-transfer.json"
        ref=json.loads(ref_path.read_bytes())
        q8=json.loads((HERE.parent/"kv-c4-k8v5/kv-serving.json").read_bytes())["arms"]["q8"]
        assert report["package_sha256"]==json.loads((directory/"job.json").read_bytes())["package_sha256"]
        assert report["previous_sha256"]==sha(ref_path) and [before,after] in report["timed_pairs"]
        assert pair["phase"]=="complete"
        control=ref["trial"]["rounds"][0]["generated_ids"]
        natural=pair["answer_grades"]["cases"]==ref["trial"]["answer_grades"]["cases"]
        assert natural==pair["identical_answer_paths"]
        assert set(pair["heads"])==set(ref["trial"]["heads"])==set(q8["heads"]) and len(pair["heads"])==28
        exact={k for k,v in pair["heads"].items() if v["sha256"]==ref["trial"]["heads"][k]["sha256"]}
        assert exact=={k for k,v in pair["heads"].items() if v["fp32_exact"]} and len(exact)==pair["exact_heads"]
        controls=pair["rounds"]
        assert [v["arm"] for v in controls]==[before,after,after,before]
        bursts=[verify_burst(root,root/f"{before}-to-{after}"/f"projection-{i}-{row['arm']}",row,control)
                for i,row in enumerate(controls,2)]
        preserved=len(exact)==28 and natural and all(b["matched_tokens"] for b in bursts)
        assert preserved==pair["measured_quality_preserved"]
        gains=[100*(bursts[c]["continuation_aggregate_tok_s"]/bursts[b]["continuation_aggregate_tok_s"]-1)
               for b,c in ((0,1),(3,2))]
        costs=[]
        for row in controls:
            late=row["decode_profile"][-30:]
            assert len(late)==row["full_width_continuation_steps"] and all(len(s["positions"])==4 for s in late)
            fields=("expert_upload_bytes","pinned_retained_fills","pinned_retained_packs","pinned_retained_bytes",
                    "pinned_retained_prepare_ns","pinned_retained_wait_ns","gathered_prepare_ns")
            raw={k:sum(s["counters"].get(k,0) for s in late) for k in fields}
            assert raw["expert_upload_bytes"]==row["late_expert_upload_bytes"] and raw["pinned_retained_fills"]>0
            costs.append(dict(arm=row["arm"],native_median_step_ms=row["median_native_step_ms"],
                              mean_counters={k:v/len(late) for k,v in raw.items()}))
        return dict(checkpoint=report["checkpoint"],package_sha256=report["package_sha256"],archive_sha256=sha(archive),
                    partial_report_sha256=sha(root/"report.json"),pair=[before,after],raw_http=bursts,
                    paired_late_gain_percent=gains,exact_heads=len(exact),measured_quality_preserved=preserved,
                    exact_uncertain_heads=sum(k in exact and v["control_top_probability"]<=0.9 for k,v in q8["heads"].items()),
                    natural_correct=pair["answer_grades"]["correct"],hosted_correct=pair["answer_grades"]["hosted_correct"],
                    capped=pair["answer_grades"]["capped"],peak_clients=4,
                    matched_native_grants_per_order=[p["matched_native_work"] for p in pair["pairs"]],
                    native_late_grants=costs,
                    median_ttft_s={a:median(b["ttft_p50_s"] for b in bursts if b["arm"]==a) for a in (before,after)})


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1]),*sys.argv[2:]),indent=2))
