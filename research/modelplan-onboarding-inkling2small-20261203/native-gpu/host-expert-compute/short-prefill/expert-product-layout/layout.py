"""Generate a native packed-product variant and independently price its actual weight layouts."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

SOURCE_SHA="7514b7e753912f37dd5191bc17bdbf243d30ce6e551d85b00af6c7a6698bb712"


def generate(source, destination):
    raw=source.read_bytes()
    assert sha256(raw).hexdigest()==SOURCE_SHA
    text=raw.decode()
    old="template <int B, bool Mul1>\n__device__ __forceinline__ void product_warp_layout"
    assert text.count(old)==1
    text=text.replace(old,old.replace("bool Mul1>","bool Mul1, unsigned Group = 0>"))
    old="const uint32_t *packed =\n        raw + (static_cast<size_t>(tile) * (n / 16) + blockIdx.x) * (8 * B);\n    const uint32_t hi ="
    assert text.count(old)==1
    text=text.replace(old,"const uint32_t *packed =\n        raw + packed_tile_index<Group>(tile, blockIdx.x, k / 16, n / 16) * (8 * B);\n    const uint32_t hi =")
    destination.write_text('#include "packed_tile_index.cuh"\n'+text)


def cpu_prices(folder):
    import numpy as np

    fixture=json.loads((folder/"operator-fixtures.json").read_bytes())
    results=[]
    for filename,bank in fixture["banks"].items():
        raw=(folder/filename).read_bytes()
        assert sha256(raw).hexdigest()==bank["sha256"]
        for v in bank["fields"]:
            if not v["key"].endswith(".trellis"):
                continue
            bits=bank["bits"]
            k,n=(2304,4608) if ".w2." in v["key"] else (4608,2304)
            data=raw[v["start"]:v["start"]+v["bytes"]]
            assert sha256(data).hexdigest()==v["sha256"]
            source=np.frombuffer(data,dtype="<u4").reshape(k//16,n//16,8*bits)
            for group in (1,8):
                structure=source.reshape(k//16,n//(16*group),group,8*bits)
                output=np.empty((n//(16*group),k//16,group,8*bits),dtype="<u4")
                times=[]
                for sweep in range(6):
                    start=perf_counter_ns()
                    np.copyto(output,structure.transpose(1,0,2,3))
                    if sweep:
                        times.append((perf_counter_ns()-start)/1e6)
                assert np.array_equal(output.transpose(1,0,2,3),structure)
                results.append(dict(field=v["key"],group=group,bytes=len(data),input_sha256=v["sha256"],
                    output_sha256=sha256(output.tobytes()).hexdigest(),median_copy_ms=median(times),times_ms=times))
    return dict(checkpoint=fixture["checkpoint"],fields=results,scope="Five warm CPU timings after one untimed sweep, using a preallocated host destination.")


if __name__=="__main__":
    if sys.argv[1]=="generate":
        generate(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        print(json.dumps(cpu_prices(Path(sys.argv[2])),indent=2))
