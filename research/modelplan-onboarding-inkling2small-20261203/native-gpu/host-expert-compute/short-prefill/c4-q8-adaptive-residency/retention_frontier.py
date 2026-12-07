"""Compare causal rank scoring and fixed-capacity future-aware bounds on the two admitted layouts."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("four_grants", "four_grants_decayed", "eight_grants_flat", "eight_grants_ranked")


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def summarize(values):
    return dict(minimum=float(np.min(values)), median=float(np.median(values)), maximum=float(np.max(values)))


def target_budget(outside_ms, routed_ms, copy_ms, budget_ms):
    """Invert the layer-local model for each history. All serial kernel times scale together."""
    def duration(fraction):
        return outside_ms * fraction + np.maximum(routed_ms * fraction, copy_ms).sum(axis=1)

    copy_only = duration(0)
    feasible = copy_only < budget_ms
    lower = np.zeros(len(copy_only))
    upper = np.ones(len(copy_only))
    for _ in range(48):
        middle = (lower + upper) / 2
        # Each history has its own scalar factor for all 48 kernels and outside work.
        fits = (outside_ms * middle + np.maximum(routed_ms * middle[:, None], copy_ms).sum(axis=1)) <= budget_ms
        lower = np.where(fits, middle, lower)
        upper = np.where(fits, upper, middle)
    speeds = 1 / lower[feasible]
    assert np.allclose(outside_ms * lower[feasible] + np.maximum(
        routed_ms * lower[feasible, None], copy_ms[feasible]).sum(axis=1), budget_ms, atol=1e-9)
    return dict(trace_offsets=len(copy_only), copy_only_fits=int(feasible.sum()),
                copy_only_ms=summarize(copy_only), uniform_kernel_speedup_on_feasible_offsets=summarize(speeds) if speeds.size else None,
                outside_budget_with_current_routed_kernels_ms=summarize(budget_ms - np.maximum(routed_ms, copy_ms).sum(axis=1)))


def run(short, repo):
    source = short / "kv-c4-k8v5/cache-retention"
    sys.path.insert(0, str(source))
    from oracle import min_reads, self_check

    original = read(source / "c4-native-retention-report.json")
    fixture = source / "c4-retention-routes.npz"
    expanded_dir = short / "c4-q8-adaptive-residency/static"
    prior = read(expanded_dir / "static.json")
    receipts = prior["arms"]["mean_4GiB"]
    expanded_file = expanded_dir / "mean_4GiB-policy.json"
    expanded = read(expanded_file)
    assert receipts["native_policy_sha256"] == digest(expanded_file)
    assert digest(fixture) == original["fixture_sha256"] == prior["fixture_sha256"]
    assert digest(source / "retention.rs") == original["comparator_sha256"]
    with np.load(fixture, allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0, 1, 3, 2, 4).astype("<u4")
        host, base_caps, names = f["host_bytes"], f["slots"], f["names"].tolist()
    assert routes.shape == (33, 63, 48, 4, 8) and names == prior["cases"]
    exp_caps = np.array(expanded["borrowed_decode_cache_slots"][-1], "<u4")
    exp_host = host.copy()
    for l in range(48):
        sizes = set(map(int,host[l])) - {0}
        assert len(sizes) == 1
        new_fixed = set(expanded["device_resident_ids"][l])
        old_fixed = set(np.flatnonzero(host[l] == 0))
        donors = sorted(old_fixed - new_fixed)
        assert new_fixed <= old_fixed and int(exp_caps[l])-int(base_caps[l]) == len(donors)
        exp_host[l, donors] = next(iter(sizes))
    assert int(exp_caps.sum()) == 765 and int(base_caps.sum()) == 426
    assert int((exp_host.astype(np.int64)-host).sum()) == receipts["donor_weight_bytes"]
    limits_path = short / "c4-q8-scaling/routed-layer-ceilings.json"
    limits = read(limits_path)
    bandwidth = limits["rates_GB_s"]["registered_host_copy_replay"]
    representative = limits["four_pageable_eight_projections"]
    routed_compute = np.mean([[layer["routed_kernels_ms"] for layer in w["layers"]]
                              for w in representative["windows"]], axis=0)
    outside = representative["mean_outside_kernels_ms"]
    assert routed_compute.shape == (48,) and representative["checkpoint"] == original["checkpoint"]
    commit = read(short / "c4-q8-sharding/frontier.json")["commits"]["decayed"]
    result = dict(checkpoint=original["checkpoint"], fixture_sha256=digest(fixture), native_commit=commit,
                  source_sha256=original["production_source_sha256"], oracle_sha256=digest(source/"oracle.py"),
                  compiler=subprocess.check_output(["rustc","--version"],text=True).strip(),
                  causal_method_sha256=digest(HERE/"rank_replay.rs"), floor_checked_instances=self_check(),
                  kernel_budget_sha256=digest(limits_path), registered_bandwidth_GB_s=bandwidth,
                  late_budget_GB_at_100_agg=bandwidth*.040, layouts={})
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp)
        for name, identity in original["production_source_sha256"].items():
            target = w / name
            target.write_bytes(subprocess.check_output(["git","-C",repo,"show",
                f"{commit}:crates/memra-engine/src/inkling2_gpu/{name}"]))
            assert digest(target) == identity
        test_dependency = w / "expert_waves.rs"
        test_dependency.write_bytes(subprocess.check_output(["git","-C",repo,"show",
            f"{commit}:crates/memra-engine/src/inkling2_gpu/expert_waves.rs"]))
        result["test_dependency_sha256"] = digest(test_dependency)
        (w / "main.rs").write_bytes((HERE / "rank_replay.rs").read_bytes())
        for flags, name in [(["--test"], "test"), ([], "replay")]:
            subprocess.run(["rustc","--edition=2024","-O",*flags,w/"main.rs","-o",w/name],check=True)
        tests = subprocess.check_output([w/"test"],text=True)
        assert "honors_session_reordering_boundaries_and_duplicates ... ok" in tests and "0 failed" in tests
        result["test_result"] = next(l for l in tests.splitlines() if l.startswith("test result:"))
        routes.tofile(w/"routes")
        for layout, prices, caps in [("stock",host,base_caps),("expanded",exp_host,exp_caps)]:
            prices.astype("<u4").tofile(w/"sizes")
            caps.astype("<u4").tofile(w/"slots")
            start = monotonic()
            subprocess.run([w/"replay",w/"routes",w/"sizes",w/"slots",w/"counts"],check=True)
            arrays = np.fromfile(w/"counts","<u8").reshape(33,63,48,4,2)
            assert np.array_equal(arrays[:,:11], np.repeat(arrays[:,:11,:,:1,:],4,axis=3))
            assert (arrays[...,1] <= arrays[...,0]).all()
            cold, late, retained = arrays[...,0].sum(axis=(1,2)), arrays[:,33:,:,:,0].sum(axis=(1,2)), arrays[:,33:,:,:,1].sum(axis=(1,2))
            estimates = {}
            for m, mode in enumerate(MODES):
                delta = (late[:,1].astype(float)-late[:,m])/30e9
                estimates[mode] = dict(late_GB_per_step=summarize(late[:,m]/30e9),
                    late_retained_fill_GB_per_step=summarize(retained[:,m]/30e9),
                    late_GB_saved_vs_decayed=summarize(delta), offsets_below_decayed=int((delta>0).sum()),
                    offsets_above_decayed=int((delta<0).sum()), synchronous_late_GB=float(late[0,m]/30e9))
            full_floor, late_floor = np.zeros((33,48),np.int64), np.zeros((33,48),np.int64)
            for i, name in enumerate(names):
                ref = original["cases"][name]
                if layout == "stock":
                    assert (int(cold[i,0]),int(cold[i,1]),int(late[i,0]),int(late[i,1])) == (
                        ref["native_full"],ref["decayed_full"],ref["native_late"],ref["decayed_late"])
                else:
                    assert ref["native_full"]-int(cold[i,0]) == receipts["decode_saved_bytes"][i]
                    assert ref["native_late"]-int(late[i,0]) == receipts["late_saved_bytes"][i]
                for layer in range(48):
                    panels = routes[i,:,layer].reshape(63,32)
                    grants = [set(int(e) for e in grant if prices[layer,e]) for grant in panels]
                    cost = int(prices[layer].max())
                    full_floor[i,layer] = min_reads(grants,int(caps[layer]),warm=False)*cost
                    late_floor[i,layer] = min_reads(grants[33:],int(caps[layer]),warm=True)*cost
                if layout == "stock":
                    assert int(full_floor[i].sum()) == ref["cold_full_floor"]
                    assert int(late_floor[i].sum()) == ref["ideal_warm_late_floor"]
            native_late_layers = arrays[:,33:,:,1,0].sum(axis=1).astype(np.int64)
            assert (late_floor <= native_late_layers).all()
            assert (full_floor.sum(axis=1)[:,None] <= cold).all()
            # Perfect overlap per layer, then average across late grants. This relaxes
            # per-grant coincidences, so even the ceiling can overstate attainable speed.
            scenarios, targets = {}, {}
            for label, layer_bytes in (("native_decayed",native_late_layers),("ideal_warm",late_floor)):
                copy_ms = layer_bytes / (30e6*bandwidth)
                ms = outside + np.maximum(routed_compute,copy_ms).sum(axis=1)
                scenarios[label] = summarize(4000/ms)
                targets[label] = target_budget(outside, routed_compute, copy_ms, 40)
            result["layouts"][layout] = dict(slots=int(caps.sum()), fixed_experts=int((prices==0).sum()),
                native_modes=estimates,cold_full_floor_GB=summarize(full_floor.sum(axis=1)/1e9),
                ideal_warm_late_GB_per_step=summarize(late_floor.sum(axis=1)/30e9),
                ideal_synchronous_late_GB_per_step=float(late_floor[0].sum()/30e9),
                lower_bound_below_link_budget=int((late_floor.sum(axis=1)/30e9 < bandwidth*.040).sum()),
                modeled_eight_rule_ceiling_agg_tok_s=scenarios, budget_for_100_agg=targets,
                floor_gap_median_MB_by_layer=np.median((native_late_layers-late_floor)/30e6,axis=0).tolist(),
                per_offset={name:dict(modes_late_bytes=late[i].tolist(), modes_full_bytes=cold[i].tolist(),
                                      warm_late_floor_bytes=int(late_floor[i].sum()),cold_full_floor_bytes=int(full_floor[i].sum()))
                            for i,name in enumerate(names)}, analysis_s=monotonic()-start)
    result["analysis_sha256"] = digest(Path(__file__))
    result["scope"] = ("All 33 offsets reuse the same four histories. Causal variants were specified before inspecting outputs. "
        "Neither variant was tuned on these data. Future-aware scores allow bypass and free choice of warm IDs for the late window. "
        "The finite-capacity bound only prices selected host-backed weights. The aggregate throughput scenarios extrapolate measured "
        "eight-projection kernel durations over these routes and assume peak registered PCIe copies with perfect layer-local overlap. "
        "They are conditional projections, not measured serving rates.")
    return result


if __name__ == "__main__":
    short, repo, out = map(Path,sys.argv[1:])
    report = run(short,repo)
    tmp = out.with_suffix(".pending")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    tmp.replace(out)
