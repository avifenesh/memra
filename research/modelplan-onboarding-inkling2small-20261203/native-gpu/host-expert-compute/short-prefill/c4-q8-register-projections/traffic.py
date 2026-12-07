"""Account for useful checkpoint weights and activation read requests per CUDA mapping."""

from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent


def read(p):
    return json.loads(p.read_bytes())


def sector_count(offsets, transfer_bytes):
    return len({byte // 32 for start in offsets for byte in range(start, start + transfer_bytes)})


def analyze():
    trace, fixture = read(HERE / "trace-profile.json"), read(HERE / "fixtures.json")
    scan_path = SHORT.parent / "mel-native-dense-blocks/all.json"
    expected = read(SHORT / "device-read-bandwidth/weight-footprint.json")["source_sha256"]["all.json"]
    assert sha256(scan_path.read_bytes()).hexdigest() == expected
    scan = read(scan_path)
    assert scan["revision"] == trace["checkpoint"] == fixture["checkpoint"]
    names = dict(query="attn.wq_du.weight", gate="attn.gate_attn.weight", output="attn.wo_ud.weight", router="mlp.gate.weight")
    table = {}
    for role, name in names.items():
        n, k = fixture["weights"][role]["receipt"]["shape"]
        rows = [scan["rows"][f"model.llm.layers.{i}.{name}"] for i in range(48)]
        assert all(r["verified_words"] == n*k and r["raw_bytes"] == n*k*2 for r in rows)
        sizes = [r["data_bytes"] + r["descriptor_bytes"] for r in rows]
        assert sizes[0] == fixture["weights"][role]["receipt"]["representation_bytes"]
        stock_input = 4 * k * 4 * ((n+7)//8)
        register_input = {str(cols): 4 * k * 4 * ((n+cols-1)//cols) for cols in (1, 2)}
        times = [mean(w["layers"][i][role] for w in trace["windows"]) for i in range(48)]
        table[role] = dict(matrix=[n,k], total_checkpoint_bytes=sum(sizes), mean_net_ms=sum(times),
                           useful_weights_GB_s=sum(sizes)/(sum(times)*1e6), byte_range_by_layer=[min(sizes),max(sizes)],
                           activation_working_set_bytes=4*k*4, requested_stock_activation_bytes=stock_input,
                           requested_register_activation_bytes=register_input,
                           layer_zero_stock_blocks=(n+7)//8,
                           layer_zero_register_blocks={f"{warps}warps_{cols}columns": (n+warps*cols-1)//(warps*cols)
                                                       for warps in (4,8) for cols in (1,2)})
    stride = [16*4*lane for lane in range(32)]
    direct = [sector_count([off + 16*q for off in stride],16) for q in range(4)]
    contiguous = sector_count([16*lane for lane in range(32)],16)
    union = sector_count(stride,64)
    assert direct == [32]*4 and contiguous == 16 and union == 64
    return dict(checkpoint=trace["checkpoint"], packed_scan_sha256=expected, complete_trace_sha256=trace["full_activity_sha256"],
                roles=table, four_row_quartet_access=dict(sectors_per_warp_instruction=direct,
                    sectors_if_lane_contiguous=contiguous, distinct_sectors_across_four_instructions=union),
                scope="Useful packed bytes include native descriptors and count each weight once. Activation bytes count "
                "logical input requests per matrix across all CTAs or warps. A 32-byte sector calculation describes addresses "
                "issued by one warp. It excludes broadcast and cache hits in subsequent blocks and makes no claim about DRAM traffic.")


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2))
