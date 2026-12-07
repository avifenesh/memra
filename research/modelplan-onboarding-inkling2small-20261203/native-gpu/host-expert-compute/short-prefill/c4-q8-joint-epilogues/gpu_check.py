"""Compare packed rows with independent prior-revision CUDA calls, including each session's history."""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

I, P, D, L = ct.c_int, ct.c_void_p, ct.c_double, ct.c_int64
HIST = ct.POINTER(ct.c_uint64)
POS = ct.POINTER(L)


def function(lib, name, types):
    fn = getattr(lib, "memra_ink2g_" + name)
    fn.argtypes = types
    fn.restype = I
    return fn


def ptr(tensor):
    return None if tensor is None else tensor.data_ptr()


def kernel_checks(here):
    receipt = json.loads((here / "operator-build.json").read_bytes())
    libraries = {}
    for arm in ("scalar", "joint"):
        path = here / (arm + ".so")
        assert sha256(path.read_bytes()).hexdigest() == receipt[arm]["binary_sha256"]
        libraries[arm] = ct.CDLL(str(path))
    old_heads = function(libraries["scalar"], "heads", [I,P,P,D,D,P,L,I,D,P,L,I,I,I,P])
    new_heads = function(libraries["joint"], "session_heads", [I,P,P,D,D,POS,I,D,I,I,I,P])
    old_conv = function(libraries["scalar"], "conv_tiled", [I,P,P,P,P,P,I,P,P,I,I,I,P,I,P])
    new_conv = function(libraries["joint"], "session_conv", [I,P,HIST,HIST,P,P,I,P,P,I,I,I,P])
    device = torch.cuda.get_device_name()
    assert "RTX PRO 6000" in device and torch.cuda.get_device_capability() == (12, 0)
    stream = torch.cuda.current_stream().cuda_stream
    counts = dict(heads=0, convolution=0, history=0)
    cases = dict(heads=0, convolution=0)

    def exact(field, left, right):
        assert left.shape == right.shape and torch.equal(left.view(torch.int32), right.view(torch.int32)), field
        counts[field] += left.numel()

    fixture = json.loads((here / "capture.json").read_bytes())
    assert sha256((here / "captured.npz").read_bytes()).hexdigest() == fixture["capture_sha256"]
    generator = torch.Generator(device="cpu").manual_seed(725)
    with torch.inference_mode(), np.load(here / "captured.npz", allow_pickle=False) as data:
        for rows in (2, 4, 8):
            positions = [0, 1025, 8191, 262143, 96, 111111, 42, 65536][:rows]
            pos = (L * rows)(*positions)
            for mode, heads, width, scaled, floor in ((0,48,128,True,256), (0,48,16,True,256),
                                                        (0,8,128,False,0), (1,8,128,False,0)):
                control = torch.randn((rows, heads, width), generator=generator).cuda()
                candidate = control.clone()
                scale = torch.randn((heads, width), generator=generator).cuda() if scaled else None
                for row, position in enumerate(positions):
                    value = ptr(control[row])
                    assert old_heads(mode,value,ptr(scale),0.9,1e-6,None,position,floor,0.125,value,0,1,heads,width,stream) == 0
                assert new_heads(mode,ptr(candidate),ptr(scale),0.9,1e-6,pos,floor,0.125,rows,heads,width,stream) == 0
                exact("heads", control, candidate)
                cases["heads"] += 1
            for key, spec in fixture["cases"].items():
                source = torch.from_numpy(data[key + "_x"].copy()).cuda()
                taps = torch.from_numpy(data[key + "_taps"].copy()).cuda()
                dynamic = torch.from_numpy(data[key + "_dyn"].copy()).cuda() if spec["dynamic"] else None
                kernel = 4
                channels, groups = spec["channels"], spec["groups"]
                mode = int(spec["dynamic"])
                for store in (True, False):
                    states = []
                    for row in range(rows):
                        initial = source[row:row+kernel-1].clone()
                        other = torch.full_like(initial, -98765.25)
                        banks = [initial, other] if row % 2 == 0 else [other, initial]
                        states.append((banks, [x.clone() for x in banks]))
                    for step in range(3):
                        indices = [kernel - 1 + row + step for row in range(rows)]
                        x = source[indices].contiguous()
                        dyn = dynamic[indices].contiguous() if dynamic is not None else None
                        residual = source[[v + 8 for v in indices]].contiguous()
                        gold, trial = residual.clone(), residual.clone()
                        before, after = [], []
                        for row, (control, candidate) in enumerate(states):
                            active = (row + (step if store else 0)) % 2
                            target = 1-active
                            before.append(ptr(candidate[active]))
                            after.append(ptr(candidate[target]) if store else 0)
                            add = None if step == 0 else (gold[row] if step == 1 else residual[row])
                            assert old_conv(mode,ptr(x[row]),ptr(control[active]),ptr(control[target]) if store else None,
                                            ptr(taps),ptr(dyn[row]) if dyn is not None else None,groups,ptr(add),
                                            ptr(gold[row]),1,channels,kernel,None,0,stream) == 0
                        add = None if step == 0 else (trial if step == 1 else residual)
                        addresses = ct.c_uint64 * rows
                        assert new_conv(mode,ptr(x),addresses(*before),addresses(*after),ptr(taps),ptr(dyn),groups,
                                        ptr(add),ptr(trial),rows,channels,kernel,stream) == 0
                        exact("convolution", gold, trial)
                        for control, candidate in states:
                            for a, b in zip(control, candidate, strict=True):
                                exact("history", a, b)
                        cases["convolution"] += 1
    for invalid in (1, 9):
        assert new_heads(0,1,None,1.,1e-5,(L * 9)(),0,0.,invalid,1,16,stream) == 45015
        assert new_conv(0,1,(ct.c_uint64 * 9)(),(ct.c_uint64 * 9)(),2,None,0,None,3,invalid,1,4,stream) == 45017
    assert cases == dict(heads=12, convolution=144)
    return dict(device=device, checkpoint=fixture["checkpoint"], capture_sha256=fixture["capture_sha256"],
                receipts=receipt, exact_float32_values=counts, cases=cases, invalid_width_checks=4)


if __name__ == "__main__":
    print(json.dumps(kernel_checks(Path(__file__).resolve().parent), indent=2))
