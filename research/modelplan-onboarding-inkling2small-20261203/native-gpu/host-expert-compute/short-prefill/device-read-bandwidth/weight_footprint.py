"""Price model-weight traffic on the real four-user Q8 routes, with explicit scheduling assumptions."""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FAMILIES = {
    "query": "attn.wq_du.weight", "gate": "attn.gate_attn.weight", "attention_output": "attn.wo_ud.weight",
    "key": "attn.wk_dv.weight", "value": "attn.wv_dv.weight", "sink": "attn.attn_sink_proj.weight",
    "relative": "attn.wr_du.weight", "expert_router": "mlp.gate.weight",
}
DYNAMIC = ("attn.k_sconv.weight_proj", "attn.v_sconv.weight_proj")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sizes(headers, ledger, packed, emitted_vocab):
    index = headers/"model.safetensors.index.json"
    assert digest(index) == ledger["publisher_index_sha256"]
    placements = read(index)["weight_map"]
    experts = np.zeros((48,384),dtype=np.int64)
    fields = np.zeros_like(experts)
    shared, output = {}, {}
    pattern = re.compile(r"model.llm.layers\.(\d+)\.mlp\.experts\.(\d+)\.(w[123])\.(trellis|suh|svh|mul1)")
    for name, source in ledger["objects"].items():
        metadata = headers/(name+".metadata")
        assert digest(metadata) == source["metadata_sha256"]
        raw = metadata.read_bytes()
        tensors = json.loads(raw[8:8+int.from_bytes(raw[:8],"little")])
        for key, item in tensors.items():
            if key == "__metadata__":
                continue
            assert placements[key] == name
            lo, hi = item["data_offsets"]
            size = hi-lo
            match = pattern.fullmatch(key)
            if match:
                layer, expert = map(int, match.groups()[:2])
                if match[4] != "mul1":
                    experts[layer,expert] += size
                    fields[layer,expert] += 1
            elif key == "model.llm.unembed.weight":
                assert item["shape"] == [201024,4608] and item["dtype"] == "BF16"
                encoding = packed["rows"][key]
                assert encoding["raw_bytes"] == size and encoding["verified_words"]*2 == size
                words = item["shape"][1]*(item["shape"][0]-emitted_vocab)
                assert words >= 0 and words % 256 == 0
                omitted = words // 256
                total_blocks = encoding["descriptor_bytes"] // 8
                # Only aggregate raw-block counts survived the original full-model scan.
                raw_low = max(0,encoding["raw_blocks"]-(total_blocks-omitted))
                raw_high = min(omitted,encoding["raw_blocks"])
                full = encoding["data_bytes"]+encoding["descriptor_bytes"]
                output = dict(stored_bytes=full, emitted_rows=emitted_vocab,
                              upper_bytes=full-omitted*392-raw_low*128,
                              lower_bytes=full-omitted*392-raw_high*128)
            elif key.startswith("model.llm.layers."):
                _, _, _, layer, suffix = key.split(".",4)
                if suffix in FAMILIES.values() or suffix in DYNAMIC:
                    assert item["dtype"] == "BF16" and len(item["shape"]) == 2
                    if suffix in DYNAMIC:
                        assert item["shape"] == [32, 4608]
                    encoding = packed["rows"][key]
                    assert encoding["raw_bytes"] == size and encoding["verified_words"]*2 == size
                    shared[int(layer),suffix] = encoding["data_bytes"]+encoding["descriptor_bytes"]
    dynamic = {(layer, key) for layer in range(5, 48, 6) for key in DYNAMIC}
    assert {key for key in shared if key[1] in DYNAMIC} == dynamic
    assert fields.min() == fields.max() == 9 and len(shared) == 48*8+len(dynamic) and output["lower_bytes"] > 0
    dense = np.array([sum(shared[layer, s] for s in FAMILIES.values())
                      + sum(shared.get((layer, s), 0) for s in DYNAMIC) for layer in range(48)])
    return experts, dense, output, sum(shared[key] for key in dynamic)


def warm_miss_counts(grants, capacity):
    next_use = {}
    future = [None]*len(grants)
    for i in reversed(range(len(grants))):
        future[i] = {e:next_use.get(e,len(grants)) for e in grants[i]}
        next_use.update(dict.fromkeys(grants[i],i))
    cached = set(sorted(next_use,key=lambda e:(next_use[e],e))[:capacity])
    misses = []
    for i, picked in enumerate(grants):
        misses.append(len(picked-cached))
        next_use.update(future[i])
        cached = set(sorted(cached|picked,key=lambda e:(next_use[e],e))[:capacity])
    return misses


def price(dense, head, expert, h2d, device_rate, link_rate):
    # Ideal full chip bandwidth for useful matrix bytes. Report two dependency models.
    shared_ms = dense / (device_rate*1e6)
    head_ms = head / (device_rate*1e6)
    expert_ms = expert / (device_rate*1e6)
    transfer_ms = h2d / (link_rate*1e6)
    early = np.maximum(expert_ms.sum(axis=1)+shared_ms.sum()+head_ms, transfer_ms.sum(axis=1))
    local = shared_ms.sum()+head_ms+np.maximum(expert_ms,transfer_ms).sum(axis=1)
    assert np.all(local >= early-1e-8)
    return dict(device_read_GB_s=device_rate, host_copy_GB_s=link_rate,
                overlap_across_layers_mean_ms=float(early.mean()), overlap_across_layers_agg_tok_s=4000/early.mean(),
                route_before_transfer_mean_ms=float(local.mean()), route_before_transfer_agg_tok_s=4000/local.mean())


def analyze(short, headers, repo, packing, config):
    sys.path[:0] = [str(short/"c4-q8-sharding"), str(short/"kv-c4-k8v5/cache-retention")]
    from frontier import native
    from oracle import min_reads
    fixture = short/"kv-c4-k8v5/cache-retention/c4-retention-routes.npz"
    source = short/"c4-q8-sharding/frontier.json"
    record = read(source)
    coverage = short/"c4-q5-fold-projections/shape-coverage.json"
    ledger_path = short/"c4-shard-backing/control/range-ledger.json"
    ledger = read(ledger_path)
    assert ledger["revision"] == record["checkpoint"] == read(coverage)["checkpoint"]
    assert set(read(coverage)["families"]) == set(FAMILIES)
    assert all(sum(v["calls"].values()) == 48 for v in read(coverage)["families"].values())
    assert digest(fixture) == record["input_sha256"][fixture.name]
    encoded = read(packing)
    control = short/"kv-c4-k8v5/kv-serving.json"
    serving = read(control)
    assert encoded["revision"] == ledger["revision"] == serving["checkpoint"]
    assert encoded["saved_weight_allocation_bytes"] == serving["arms"]["q8"]["ready"]["bf16_block_bytes_saved"]
    source_text = read(config)["text_config"]
    assert source_text["vocab_size"] == 201024 and source_text["unpadded_vocab_size"] == 200058
    full, dense, head_region, dynamic = sizes(headers,ledger,encoded,source_text["unpadded_vocab_size"])
    head = head_region["upper_bytes"]
    with np.load(fixture,allow_pickle=False) as f:
        routes = f["rows"][f["indexes"]].transpose(0,1,3,2,4).reshape(-1,63,48,32)
        host, caps, names = f["host_bytes"], f["slots"], f["names"].tolist()
    assert np.array_equal(host[host!=0], full[host!=0])
    i = names.index("synchronous")
    late = routes[i,33:]
    bytes_per_rank = np.take_along_axis(full[None,:,:],late,axis=2)
    unique = np.zeros((30,48),dtype=np.int64)
    oracle = np.zeros_like(unique)
    sources = {p.name:digest(p) for p in (ledger_path,fixture,coverage,source,packing,config,control)}
    for layer in range(48):
        grants = [set(map(int,row)) for row in late[:,layer]]
        for j,selected in enumerate(grants):
            unique[j,layer] = sum(full[layer,e] for e in selected)
        cold = [{e for e in selected if host[layer,e]} for selected in grants]
        counts = warm_miss_counts(cold,int(caps[layer]))
        assert sum(counts) == min_reads(cold,int(caps[layer]),warm=True)
        present = {int(x) for x in host[layer] if x}
        assert len(present) == 1
        oracle[:,layer] = np.array(counts)*present.pop()
    scenarios = {"perfect_foresight_warm_slots":oracle}
    for mode, commit in record["commits"].items():
        states, checks = native(repo,commit,routes,host,caps,mode=="decayed")
        prev = record["schedules"][mode]
        assert checks == prev["source_sha256"] and sha256(states.tobytes()).hexdigest()==prev["classified_routes_sha256"]
        uploaded = np.zeros_like(unique)
        for j,row in enumerate(late):
            for layer,picks in enumerate(row):
                misses = set(map(int,picks[states[i,33+j,layer]>=2]))
                uploaded[j,layer] = sum(host[layer,e] for e in misses)
        np.testing.assert_array_equal(uploaded.sum(axis=1),[s["gpu_weight_bytes"] for s in prev["cases"]["synchronous"]["late_steps"]])
        scenarios[mode] = uploaded
    solo = bytes_per_rank.reshape(30,48,4,8).sum(axis=(1,3))
    nominal = 1597.0
    rates = {"manufacturer_nominal": nominal}
    measured = HERE/"device-bandwidth.json"
    if measured.is_file():
        observed = read(measured)
        assert observed["phase"]=="complete" and observed["gpu"]=="NVIDIA RTX PRO 6000 Blackwell Server Edition"
        rates["fastest_median_sequential_probe"] = max(observed["median_read_GB_s"].values())
        sources[measured.name] = digest(measured)
    plans = {}
    for mode, traffic in scenarios.items():
        plans[mode] = dict(host_expert_GB_per_step=float(traffic.sum(axis=1).mean()/1e9),
            prices={f"{device}/{link}": price(dense,head,unique,traffic,rate,record["rates_GB_s"][link])
                    for device,rate in rates.items() for link in ("pcie_line_rate","registered_host_copy_replay")})
    return dict(checkpoint=ledger["revision"],source_sha256=sources,
        nominal_device_GB_s=nominal,specification="https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/",
        dense_and_emitted_logit_head_GB=(dense.sum()+head)/1e9,dynamic_convolution_bytes=dynamic,emitted_logit_head=head_region,
        solo_selected_expert_GB_per_step=(solo.mean(axis=0)/1e9).tolist(),
        four_distinct_expert_GB_per_step=float(unique.sum(axis=1).mean()/1e9),
        four_repeated_rank_expert_GB_per_step=float(bytes_per_rank.sum(axis=(1,2)).mean()/1e9),scenarios=plans,
        scope="Thirty frozen synchronous Q8 late steps. Counts actual losslessly packed payload and descriptor "
              "bytes for eight BF16 matrices per layer, sixteen dynamic convolution projections, the upper "
              "end of the 200058-row output-head byte range, and the "
              "selected EXL3 trellis and scale planes. Excludes small auxiliary tensors, "
              "KV reads/writes, activation traffic, incoming device writes, arithmetic and host overhead. Idealized "
              "one device-memory read per distinct expert and shared matrix, warm freely chosen slots for the oracle, "
              "and zero inter-step cache carry for these matrix reads. The layer-local scenario charges the dense "
              "projections before fetching a layer's misses and the head after all layers. Prices are execution "
              "scenarios, neither guaranteed speeds nor absolute hardware limits.")


if __name__ == "__main__":
    short, headers, repo, packing, config, output = map(Path,sys.argv[1:])
    result = analyze(short,headers,repo,packing,config)
    output.write_text(json.dumps(result,indent=2)+"\n")
