"""Check the wire requests and accounting assertions against the qualified baseline trace."""
import ast
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def check():
    driver = HERE / "focused_serving.py"
    tree = ast.parse(driver.read_text())
    tree.body = [node for node in tree.body if getattr(node, "name", "") in ("DecodeOptions", "check_staging", "price_trace")
                 or (isinstance(node, ast.Assign) and node.targets[0].id in ("MODES", "WORK"))]
    methods = {"json": json}
    exec(compile(tree, str(driver), "exec"), methods)
    parent = HERE.parent / "c4-q8-joint-shortlist/c4-joint-shortlist.json"
    report = json.loads(parent.read_bytes())
    arms = methods["MODES"]
    emitted = []
    native = SimpleNamespace(proc=None, stdin=SimpleNamespace(write=emitted.append))
    for arm in arms:
        for shortlist in (True, False):
            wrapped = methods["DecodeOptions"](native, arm, shortlist)
            for request in ({"prefill_sessions": [[0,0,[5],True]]}, {"decode_sessions": [[0,7],[1,9],[2,12],[3,2]]}):
                wrapped.write(json.dumps(request))
                expected = dict(request)
                if "decode_sessions" in request:
                    expected.update(joint_q8_attention=True, joint_decode_epilogues=arm == arms[1],
                                    router_shortlist=shortlist, expert_wave_transfer="overlap_gather_grouped_retained")
                assert json.loads(emitted[-1]) == expected
    steps = []
    controls = [s for s in report["activity"]["steps"] if s["arm"] == "joint_shortlist_decay"]
    for old in controls:
        before, after = dict(old, arm=arms[0]), deepcopy(old)
        after["arm"] = arms[1]
        after["counters"]["kernel_launches"] -= 1152
        for kernel in after["kernels_by_time"]:
            for role in ("heads", "conv"):
                if f"ink2g_{role}_kernel" in kernel["kernel"]:
                    assert kernel["calls"] == 768
                    kernel.update(kernel=f"ink2g_session_{role}_kernel", calls=192)
        steps.extend((before, after))
    def price(rows):
        return methods["price_trace"]({"steps": rows}, True)
    assert len(price(steps)) == 4
    for mutate in ("launch", "route", "output"):
        invalid = deepcopy(steps)
        if mutate == "launch":
            invalid[1]["counters"]["kernel_launches"] += 1
        elif mutate == "route":
            invalid[1]["counters"]["expert_upload_bytes"] += 1
        else:
            invalid[1]["output"][0] += 1
        try:
            price(invalid)
        except AssertionError:
            continue
        raise AssertionError(mutate)
    return dict(requests=len(emitted), measured_baseline_positions=[s["position"] for s in controls],
                negative_controls=3, expected_fewer_native_launches=1152, baseline_sha256=sha256(parent.read_bytes()).hexdigest(),
                driver_sha256=sha256(driver.read_bytes()).hexdigest(),
                scope="Request fields and a modeled candidate trace. Candidate timing requires the sponsored run.")


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
