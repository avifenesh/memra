"""Exercise split-copy accounting and price the production candidate on the qualified C4 trace."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from gate_trace import compare_windows, layer_activities, match_copies, predict, read_windows

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "c4-q8-joint-shortlist"


def read(path):
    return json.loads(path.read_bytes())


def check_overlap(geometry):
    roles = ("rotateILb1","selected_product","rotateILb0") * 2 + ("ink2g_swiglu_kernel",) + (
        "rotateILb1","selected_product","rotateILb0")
    def simulate(path, finish):
        records, steps = [], []
        for arm in range(2):
            origin = (arm+1)*100000
            total = 0
            for layer in range(48):
                clock = origin + layer*1000
                size, = {sum(fields) for fields in geometry["layer_bytes"][layer]}
                def event(start, stop, stream, kind, n, label):
                    tail = ("pinned\t" if kind else "") + label
                    records.append(f"{clock+start}\t{clock+stop}\t0\t{stream}\t{kind}\t{n}\t{tail}\n")
                event(1,2,0,0,0,"inkling_router_topk")
                event(3,4,0,2,128,"memcpy")
                total += 6*size
                if arm == 0:
                    event(5,35,1,1,6*size,"memcpy")
                    first = 36
                else:
                    event(5,25,1,1,4*size,"memcpy")
                    event(25,finish,1,1,2*size,"memcpy")
                    first = 26
                for i, name in enumerate(roles):
                    event(first+2*i,first+2*i+1,0,0,0,name)
                event(100,101,0,0,0,"ink2g_sum_kernel")
            steps.append(dict(arm=("grouped","early_gate")[arm],position=34,start_ns=origin,end_ns=origin+48000,
                              counters=dict(expert_upload_bytes=total, expert_upload_calls=(arm+1)*48,
                                            early_gate_waves=48*arm, early_down_bytes=arm*total//3),
                              kernel_ms=0., idle_ms=0., h2d_outside_kernels_ms=0., wall_ms=0.))
        path.write_text("".join(records)+"# end\tdropped=0\tmalformed=0\n")
        return compare_windows(path, sha256(path.read_bytes()).hexdigest(), *steps, geometry)
    with tempfile.TemporaryDirectory() as temp:
        trace = Path(temp)/"activity.tsv"
        result = simulate(trace,35)
        assert result["matched_banks"] == 48 and abs(result["one_tile_overlap_ms"]-48*5/1e6) < 1e-10
        assert result["overlap_ms"] == result["one_tile_overlap_ms"]
        try:
            simulate(trace,42)
        except AssertionError as e:
            assert "down read weights still in flight" in str(e)
        else:
            raise AssertionError("unsafe down-read ordering passed")
    return dict(banks=48, simultaneous_ns_per_bank=5, rejected_premature_down=True)


def check():
    path = PARENT / "c4-joint-shortlist.json"
    geometry = read(HERE.parent / "c4-q8-plane-uploads/plane-geometry.json")
    proof = read(PARENT / "c4-timed-windows-source.json")
    archive = PARENT / "c4-timed-windows.tsv.gz"
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest == read(PARENT / "http-verification.json")["report_sha256"]
    assert sha256(archive.read_bytes()).hexdigest() == proof["archive_sha256"]
    report = read(path)
    assert report["checkpoint"] == geometry["checkpoint"] and report["activity"]["activity_sha256"] == proof["full"]
    steps = [s for s in report["activity"]["steps"] if s["arm"] == "joint_shortlist_decay"]
    assert [s["position"] for s in steps] == [34, 36]
    rows = read_windows(archive, proof["extracted"], steps)
    windows = []
    for w, history in zip(steps, rows, strict=True):
        layers = layer_activities(history, w["counters"])
        costs = predict(layers, geometry)
        assert 0 < costs["ten_us_handoff_saved_ms"] < costs["zero_handoff_saved_ms"]
        waves = 0
        down_bytes = 0
        for i, (_, original, _) in enumerate(layers):
            plane, = {sum(fields) for fields in geometry["layer_bytes"][i]}
            trial = []
            for copy in original:
                if copy[4] > 3 * plane and copy[6] == "pinned":
                    a, b = list(copy), list(copy)
                    a[1] = b[0] = a[0] + (a[1] - a[0]) * 2 // 3
                    a[4], b[4] = copy[4] // 3 * 2, copy[4] // 3
                    trial.extend((a,b))
                else:
                    trial.append(list(copy))
            decoded = match_copies(original, trial, plane)
            waves += len(decoded)
            down_bytes += sum(d[4] for _,d in decoded)
            if decoded:
                corrupted = deepcopy(trial)
                corrupted[-1][4] += 16
                try:
                    match_copies(original, corrupted, plane)
                except (AssertionError,IndexError):
                    pass
                else:
                    raise AssertionError("altered expert copy was accepted")
        assert waves == costs["multi_expert_copies"] and 3*down_bytes == costs["multi_expert_bytes"]
        windows.append(dict(position=w["position"], replayed_split_waves=waves, replayed_down_bytes=down_bytes, **costs))
    driver = HERE / "focused_serving.py"
    tree = ast.parse(driver.read_text())
    tree.body = [n for n in tree.body if getattr(n, "name", None) == "DecodeOptions"]
    code = {"json": json}
    exec(compile(tree, str(driver), "exec"), code)
    log = []
    base = SimpleNamespace(proc=None, stdin=SimpleNamespace(write=log.append))
    for arm, transfer in (("grouped","overlap_gather_grouped_retained"), ("early_gate","overlap_gather_early_gate")):
        client = code["DecodeOptions"](base,arm,True)
        for req in ({"prefill_sessions":[[0,0,[7],True]]}, {"decode_sessions":[[0,7],[1,8],[2,9],[3,10]]}):
            client.write(json.dumps(req))
            expected = dict(req, joint_q8_attention=True, router_shortlist=True, expert_wave_transfer=transfer) if "decode_sessions" in req else req
            assert json.loads(log[-1]) == expected
    return dict(checkpoint=geometry["checkpoint"], report_sha256=digest, trace_sha256=proof["extracted"],
                interval_check=check_overlap(geometry), analyzer_sha256=sha256((HERE/"gate_trace.py").read_bytes()).hexdigest(),
                windows=windows, tested_requests=len(log), driver_sha256=sha256(driver.read_bytes()).hexdigest(),
                scope="Control CUDA trace with simulated splitting of the final multi-expert banks. GPU and HTTP savings still require measurement.")


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
