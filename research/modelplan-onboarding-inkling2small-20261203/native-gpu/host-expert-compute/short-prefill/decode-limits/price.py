"""Price expert-upload volume on qualified Layby runs at measured and encoded link rates."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent
sources = {}


def read(name):
    raw = (SHORT / name).read_bytes()
    sources[name] = sha256(raw).hexdigest()
    return json.loads(raw)


def budget(concurrency, target, mean_bytes, kernel_only, routed_at_pinned, rates):
    step_ms = 1000 * concurrency / target
    price = {}
    for name, rate in rates.items():
        copy_ms = mean_bytes / (rate * 1e6)
        allowed = step_ms * rate * 1e6
        reduction = max(0, mean_bytes - allowed)
        price[name] = dict(rate_GB_s=rate, copy_only_ms=copy_ms, copy_only_tok_s=1000*concurrency/copy_ms,
                           expert_bytes_to_remove_at_target=reduction, fraction_to_remove=reduction/mean_bytes)
    kernel_ms = 1000 * concurrency / kernel_only
    return dict(concurrency=concurrency, target_tok_s=target, target_step_ms=step_ms,
                expert_GB_per_late_grant=mean_bytes/1e9, kernel_only_ms=kernel_ms,
                kernel_ms_over_budget=max(0, kernel_ms-step_ms), current_serial_kernel_only_tok_s=kernel_only,
                ideal_layer_overlap_at_pinned_rate_tok_s=routed_at_pinned, host_copy=price)


def run():
    solo_path = 'c1-q8-router/c1-trace.json'
    solo = read(solo_path)
    verified = read('c1-q8-router/http-verification.json')
    assert verified['report_sha256'] == sources[solo_path] and solo['quality']['measured_quality_preserved']
    stock = [r for r in solo['rounds'] if r['arm']=='shortlist']
    assert len(stock)==2 and all(len(r['cases'])==4 for r in stock)
    solo_bytes = []
    for rnd in stock:
        assert all(len(c['steps'])==63 and len(c['generated_ids'])==64 and c['ids_match_control'] for c in rnd['cases'])
        solo_bytes.append(sum(t['counts']['expert_upload_bytes'] for c in rnd['cases'] for t in c['steps'][-30:]) / 120)
    assert solo_bytes[0] == solo_bytes[1]
    four = read('c4-q8-grouped-retained/c4-grouped-retained.json')
    joint = four['trials']['joint']
    assert four['checkpoint']==solo['checkpoint'] and four['gpu']==solo['gpu'] and joint['measured_quality_preserved']
    http = read('c4-q8-grouped-retained/grouped-joint-verified.json')
    counts = []
    for raw, r in zip(http['raw_http'],joint['rounds'],strict=True):
        assert raw['sha256']==r['http_result_sha256'] and raw['matched_tokens'] and raw['peak_clients']==4
        if r['arm']=='joint':
            assert r['full_width_continuation_steps']==30
            counts.append(r['late_expert_upload_bytes']/30)
    assert len(counts)==2 and counts[0]==counts[1]
    link = read('c4-q8-scaling/measured-limits.json')['rates_GB_s']
    rates = {name:link[name] for name in ('registered_host_copy_replay','pcie_line_rate')}
    single_trace = read('c4-q8-scaling/routed-layer-ceilings.json')['solo']
    four_trace = read('c4-q8-grouped-retained/joint-ceiling.json')['conditional_aggregate_tok_s']['joint']
    assert single_trace['kernel_only_tok_s'] == verified['mean_unchanged_serial_kernel_ceiling_tok_s']
    one = budget(1,40,mean(solo_bytes),single_trace['kernel_only_tok_s'],single_trace['conditional_tok_s']['registered_host_copy_replay'],rates)
    batch = budget(4,100,mean(counts),four_trace['kernels_only'],four_trace['registered_host_copy_replay'],rates)
    projections = read('c1-q8-gemv/scalar-selection.json')['selection']
    solo_saving = sum(v['projected_gpu_ms_saved'] for v in projections.values())
    one['selected_projection_model'] = dict(kernel_ms_saved=solo_saving,
            remaining_kernel_ms_over_budget=max(0,one['kernel_only_ms']-solo_saving-one['target_step_ms']))
    return dict(checkpoint=solo['checkpoint'], gpu=solo['gpu'], cache='q8', solo=one, four_user=batch,
                source_sha256=sources,
                scope='Late decode of four fixed 64-output prompts with a 262144-position primary allocation. Expert traffic averages 120 C1 grants or 30 C4 grants per order. Serial kernel times use four instrumented C1 and two C4 positions. The link-only calculation gives every target millisecond to expert copies. GPU work, KV traffic, host preparation and latency also consume resources. Byte reductions can come from sharding execution or changed residency. The modeled projection gain assumes operator timings transfer to serving.')


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
