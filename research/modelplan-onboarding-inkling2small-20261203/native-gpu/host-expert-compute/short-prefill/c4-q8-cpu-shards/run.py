"""Time complete C4 CPU assignments with authentic checkpoint weights and captured operands."""

import ctypes as ct
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import resource
from statistics import median
import struct
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = Path("/data/workspace/inkling-small")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")
    pending.replace(path)


def configure(limit):
    info = [{}]
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if not line.strip():
            info.append({})
        elif ":" in line:
            key, value = line.split(":",1)
            info[-1][key.strip()] = value.strip()
    allowed = os.sched_getaffinity(0)
    processors = [v for v in info if "processor" in v and int(v["processor"]) in allowed]
    assert len(processors) == len(allowed)
    groups = {}
    for v in processors:
        cpu = int(v["processor"])
        key = (v["physical id"], v["core id"]) if "physical id" in v and "core id" in v else ("logical",cpu)
        groups.setdefault(key, cpu)
    team = list(groups.values())[:limit]
    os.sched_setaffinity(0,team)
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS=str(len(team)),
                      OMP_DYNAMIC="FALSE", OMP_PROC_BIND="TRUE", OMP_WAIT_POLICY="PASSIVE",
                      OMP_PLACES=",".join(f"{{{cpu}}}" for cpu in team),
                      MEMRA_INKLING_EXL3_HOST_DYNAMIC_COLUMNS="0")
    return dict(cpu_model=processors[0].get("model name"), vendor=processors[0].get("vendor_id"),
                flags=processors[0].get("flags","").split(), allowed=sorted(allowed), team=team,
                affinity_source="process affinity and processor/core/package identifiers exposed by /proc/cpuinfo")


def bind(library, abi, panels):
    lib = ct.CDLL(str(library.resolve()))
    reference = abi.batch_entry(lib)
    if not panels:
        return reference
    native = lib.memra_ink2_host_batch_panels
    native.argtypes = [*reference.argtypes,ct.c_int]
    native.restype = ct.c_int
    return native


def worker_profile(probe, status, run_one):
    def read_cpu(tid):
        base = Path("/proc/self/task")/str(tid)
        stat = (base/"stat").read_text().rsplit(")",1)[1].split()
        switches = {k: int(v) for k,v in (line.split(":", 1) for line in (base/"status").read_text().splitlines()
                    if line.startswith(("voluntary_ctxt_switches:", "nonvoluntary_ctxt_switches:")))}
        result = dict(user_ticks=int(stat[11]),system_ticks=int(stat[12]),**switches)
        if (base/"schedstat").is_file():
            run,wait,slices = map(int,(base/"schedstat").read_text().split())
            result.update(running_ns=run,runnable_ns=wait,timeslices=slices)
        return result
    pmu = probe.memra_perf_open
    pmu.argtypes, pmu.restype = [ct.c_int,ct.c_uint], ct.c_int
    result = dict(repeats=3,ticks_per_second=os.sysconf("SC_CLK_TCK"),workers={},pmu_error=None)
    with ExitStack() as stack:
        counters = {}
        for tid in status["tids"]:
            for event in ("cycles","instructions","cache_references","cache_misses"):
                fd = pmu(tid, ("cycles","instructions","cache_references","cache_misses").index(event))
                if fd < 0:
                    result["pmu_error"] = os.strerror(-fd)
                    break
                counters[tid,event] = fd
                stack.callback(os.close,fd)
            if result["pmu_error"]:
                counters.clear()
                break
        before = {tid:read_cpu(tid) for tid in status["tids"]}
        for fd in counters.values():
            fcntl.ioctl(fd,0x2400,0)  # PERF_EVENT_IOC_ENABLE
        wall = time.perf_counter_ns()
        for _ in range(result["repeats"]):
            run_one()
        result["wall_ns"] = time.perf_counter_ns()-wall
        for fd in counters.values():
            fcntl.ioctl(fd,0x2401,0)  # PERF_EVENT_IOC_DISABLE
        for tid,prev in before.items():
            after = read_cpu(tid)
            result["workers"][tid] = {k:after[k]-v for k,v in prev.items()}
        for (tid,event),fd in counters.items():
            value,enabled,running = struct.unpack("=QQQ",os.read(fd,24))
            result["workers"][tid][event] = dict(count=value,time_enabled_ns=enabled,time_running_ns=running)
    return result


def build_calls(step, fixture, captures, arrays, abi):
    import numpy as np

    calls, touched, operand_rows = [], [], []
    by_layer = {}
    for entry in step["experts"]:
        by_layer.setdefault(entry["layer"], []).append(entry)
    for layer, entries in sorted(by_layer.items()):
        sample = min(fixture["cases"],key=lambda c: abs(c["layer"]-layer))
        name = sample["name"]
        hidden, scores = captures[name+"-x"], captures[name+"-weights"]
        # Four different authentic input rows. Fine-grained hidden states of the
        # original generated positions are unavailable for this isolated CPU replay.
        indices = (step["position"]+np.arange(4)) % len(hidden)
        rows = np.ascontiguousarray(hidden[indices],dtype="<f4")
        weights = scores[indices]
        assert rows.shape == (4,4608) and weights.shape == (4,8) and np.isfinite(rows).all()
        operand_rows.append(dict(layer=layer, capture_layer=sample["layer"],
            positions=[sample["positions"][int(i)] for i in indices],
            input_sha256=sha256(rows.tobytes()+weights.tobytes()).hexdigest()))
        descriptors, pairs, ranks = [], [], []
        for group, entry in enumerate(sorted(entries,key=lambda e:e["expert"])):
            expert = entry["expert"]
            prefix = f"model.llm.layers.{layer}.mlp.experts.{expert}."
            planes = []
            bits = 3 if layer < 40 else 4
            for part,k,n in (("w1",4608,2304),("w3",4608,2304),("w2",2304,4608)):
                fields = [arrays[prefix+part+"."+suffix] for suffix in ("trellis","suh","svh","mul1")]
                words, su, sv, mul = fields
                assert words.shape == (k//16,n//16,16*bits) and su.shape == (k,) and sv.shape == (n,)
                assert mul.item() == 0x83DCD12D
                touched.extend(fields[:3])
                planes.append(abi.Plane(words.ctypes.data,su.ctypes.data,sv.ctypes.data,k,n,bits))
            descriptors.append(abi.Expert(*planes,1.0))
            for rank in entry["slots"]:
                pairs.append(abi.Pair(group,rank//8,float(weights[rank//8,rank%8])))
                ranks.append(rank)
        assert len(set(ranks)) == len(ranks)
        calls.append((layer,rows,(abi.Expert*len(descriptors))(*descriptors),
                      (abi.Pair*len(pairs))(*pairs),np.empty((len(pairs),4608),dtype="<f4")))
    assert sum(len(c[3]) for c in calls) == step["rank_products"] and len(calls) == step["layers"]
    assert sum(a.nbytes for a in touched) == sum(e["bytes"] for e in step["experts"])
    return calls,touched,operand_rows


def map_fields(metadata, paths, packed):
    import numpy as np

    page = os.sysconf("SC_PAGE_SIZE")
    offsets = {}
    with packed.open("wb") as writer:
        for key,f in sorted(metadata.items(),key=lambda p:(p[1]["file"],p[1]["offset"])):
            writer.write(bytes((f["offset"]-writer.tell()) % page))
            offsets[key] = writer.tell()
            data = paths[key].read_bytes()
            assert len(data) == f["bytes"] and sha256(data).hexdigest() == f["sha256"]
            writer.write(data)
    region = np.memmap(packed,dtype="u1",mode="r")
    return {key:np.ndarray(tuple(f["shape"]),dtype=f["dtype"],buffer=region,offset=offsets[key])
            for key,f in metadata.items()}


def measure(lane, out, arrays, host, native_path, previous, host_name, progress):
    import numpy as np
    import bench as abi

    control = bind(previous,abi,False)
    kernel = bind(native_path,abi,True)
    probe = ct.CDLL(str((lane/"probe.so").resolve()))
    flush = probe.memra_evict_field
    flush.argtypes, flush.restype = [ct.c_void_p,ct.c_size_t], None
    placement = probe.memra_thread_locations
    placement.argtypes, placement.restype = [ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_int)],ct.c_int
    plan = read(lane/"assignments.json")
    fixture = read(lane/"heldout-fixture.json")
    assert fixture["revision"] == plan["checkpoint"] and digest(lane/"heldout-captures.npz") == fixture["captures_sha256"]
    caps = (fixture["gate_cap"],fixture["up_cap"])
    study = dict(host=host_name, hardware=host, checkpoint=plan["checkpoint"],
        capture_sha256=fixture["captures_sha256"], assignments_sha256=digest(lane/"assignments.json"),
        field_manifest_sha256=digest(lane/"fields.json"), native_sha256=digest(native_path),
        reference_sha256=digest(previous), cpu_probe_sha256=digest(lane/"probe.so"), cases={}, phase="timing",
        scope="CPU-only operator measurements of two complete offload assignments. All gate/up/down planes, "
              "routed experts and rank slots are physical. Hidden rows and routing weights are authentic "
              "substitute operands from nearby layers. Excludes routing, DMA, GPU math and serving. Warm "
              "immediately follows the cold execution of the same operator. Eviction flushes each source "
              "weight cache line with CLFLUSH outside timing. Process/thread counters cover native work.")
    threads = [n for n in (4,8,16,32) if n <= len(host["team"])] or [len(host["team"])]
    def team_status(n):
        tids,cpus = (ct.c_int*n)(),(ct.c_int*n)()
        assert placement(n,tids,cpus) == n and len(set(tids)) == n
        masks = [sorted(os.sched_getaffinity(tid)) for tid in tids]
        assert all(cpu in mask and set(mask) <= set(host["team"]) for cpu,mask in zip(cpus,masks))
        return dict(tids=list(tids), executing_cpus=list(cpus), affinity_masks=masks)
    def execute(calls, fn, n, panels, verify=False):
        if verify:
            for *_, target in calls:
                target.view("<u4").fill(0x7fc01e55)
        before = resource.getrusage(resource.RUSAGE_SELF)
        wall = time.perf_counter_ns()
        layer_ns = []
        for layer, rows, descriptors, pairs, target in calls:
            start = time.perf_counter_ns()
            rc = fn(descriptors,len(descriptors),pairs,len(pairs),rows.ctypes.data,len(rows),4608,2304,1,
                    n,4,*caps,target.ctypes.data,*([panels] if panels else []))
            if rc:
                raise RuntimeError(f"native layer {layer} returned {rc}")
            layer_ns.append(time.perf_counter_ns()-start)
        elapsed = time.perf_counter_ns()-wall
        after = resource.getrusage(resource.RUSAGE_SELF)
        timing = dict(wall_ns=elapsed,layer_ns=layer_ns,cpu_seconds=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime,
            voluntary_switches=after.ru_nvcsw-before.ru_nvcsw,involuntary_switches=after.ru_nivcsw-before.ru_nivcsw,
            major_faults=after.ru_majflt-before.ru_majflt,minor_faults=after.ru_minflt-before.ru_minflt)
        if verify:
            assert all(np.isfinite(c[-1]).all() for c in calls)
            timing["output_sha256"] = sha256(b"".join(c[-1].tobytes() for c in calls)).hexdigest()
        return timing
    with np.load(lane/"heldout-captures.npz",allow_pickle=False) as captures:
        for label, pos in plan["cases"].items():
            step = next(s for s in plan["steps"] if s["position"] == pos)
            calls,touched,operands = build_calls(step,fixture,captures,arrays,abi)
            gold = execute(calls,control,threads[0],None,True)["output_sha256"]
            arms = [(n,p) for n in threads for p in (1,2)]
            results = []
            order = arms.copy()
            random.Random(20261207+pos).shuffle(order)
            for trial in range(4):
                for n,p in order if trial%2 == 0 else reversed(order):
                    topology = team_status(n)
                    assert execute(calls,kernel,n,p,True)["output_sha256"] == gold
                    for a in touched:
                        flush(a.ctypes.data,a.nbytes)
                    cold = execute(calls,kernel,n,p)
                    warm = execute(calls,kernel,n,p)
                    results.append(dict(trial=trial,threads=n,panels=p,topology=topology,cold=cold,warm=warm))
            summaries = {}
            for n,p in arms:
                matched = [r for r in results if r["threads"] == n and r["panels"] == p and
                           not r["cold"]["major_faults"] and not r["warm"]["major_faults"]]
                assert len(matched) >= 2
                summaries[f"t{n}-p{p}"] = {mode:median(r[mode]["wall_ns"] for r in matched)/1e6 for mode in ("warm","cold")}
            study["cases"][label] = dict(position=pos,rank_products=step["rank_products"],layers=step["layers"],
                layer_ids=[c[0] for c in calls], H2D_saved_bytes=step["saved_H2D_bytes"],
                input_D2H_bytes=step["input_rows_to_download"]*4608*4, oracle_output_sha256=gold,
                matching_words_each_arm=step["rank_products"]*4608, operands=operands,
                raw=results, median_ms=summaries)
            in_case = study["cases"][label]
            for mode in ("warm","cold"):
                best = min(summaries,key=lambda key:summaries[key][mode])
                duration = summaries[best][mode]
                in_case[mode+"_fastest"] = dict(arm=best,ms=duration, ranks_per_second=1000*step["rank_products"]/duration,
                    fits_40ms_operator_budget=duration<=40, saved_weight_copy_ms=step["saved_H2D_bytes"]/(plan["registered_copy_GB_s"]*1e6))
            winners = {in_case[mode+"_fastest"]["arm"] for mode in ("warm","cold")}
            in_case["worker_profiles"] = {}
            for n,p in arms:
                key = f"t{n}-p{p}"
                if key in winners or (n,p) == (threads[0],1):
                    in_case["worker_profiles"][key] = worker_profile(probe,team_status(n),
                        lambda: execute(calls,kernel,n,p))
            progress(study)
            print(label,study["cases"][label]["cold_fastest"],flush=True)
    return dict(study,phase="complete")


def run(identity):
    assert digest(HERE/"files.json") == identity
    for name,value in read(HERE/"files.json").items():
        assert digest(HERE/name) == value
    result = ROOT/"results"/HERE.name
    result.mkdir(parents=True,exist_ok=True)
    def publish(row):
        save(result/"cpu-shards.json",dict(row,package_sha256=identity))
    if (result/"cpu-shards.json").is_file() and read(result/"cpu-shards.json")["phase"] == "complete":
        return
    try:
        host = configure(32)
        assert {"avx512f","avx512bw","avx512vl","avx512dq","avx512_vnni","fma","f16c"} <= set(host["flags"])
        from weights import prepare
        meta,build = read(HERE/"fields.json"),read(HERE/"build.json")
        assert meta["assignments_sha256"] == digest(HERE/"assignments.json") and meta["revision"] == build["checkpoint"]
        assert build["native_sha256"] == digest(HERE/"native.so") and build["probe_sha256"] == digest(HERE/"probe.so")
        with tempfile.TemporaryDirectory(dir=result) as tmp:
            publish(dict(checkpoint=meta["revision"],phase="staging",hardware=host))
            paths,counts = prepare(meta,Path(tmp),list(Path("/tmp").glob("memra-mel-*-weights")),
                lambda c:publish(dict(checkpoint=meta["revision"],phase="staging",bytes_by_source=c)))
            arrays = map_fields(meta["fields"],paths,Path(tmp)/"mapped-weights.bin")
            receipt = measure(HERE,result,arrays,host,HERE/"native.so",HERE/"previous.so","sponsored RTX host",publish)
            publish(dict(receipt,bytes_by_source=counts))
    except Exception:
        save(result/"cpu-shards-error.json",dict(package_sha256=identity,error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    run(sys.argv[1])
