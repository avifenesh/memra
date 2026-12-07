"""Measure cross-user expert reuse and price bytes from the marked four-user run."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent

def load(path):
    return json.loads(path.read_bytes())

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def make_layout(root):
    sys.path.insert(0, str(SHORT/'device-read-bandwidth'))
    from weight_footprint import sizes
    headers = root/'pure-mel-q8/pure-mel-q8-package/header-bundle'
    ledger = SHORT/'c4-shard-backing/control/range-ledger.json'
    encoding = root/'mel-native-dense-blocks/all.json'
    fixture = SHORT/'device-read-bandwidth/weight-footprint.json'
    hashes = load(fixture)['source_sha256']
    for source in (ledger, encoding, headers/'config.json'):
        assert digest(source)==hashes[source.name]
    experts,dense,head,_ = sizes(headers,load(ledger),load(encoding),load(headers/'config.json')['text_config']['unpadded_vocab_size'])
    assert experts.shape==(48,384) and all(len(set(layer))==1 for layer in experts)
    import numpy as np
    placement=SHORT/'kv-c4-k8v5/cache-retention/c4-retention-routes.npz'
    assert digest(placement)==hashes[placement.name]
    ready=load(SHORT/'kv-c4-k8v5/kv-serving.json')['arms']['q8']['ready']
    with np.load(placement,allow_pickle=False) as original:
        host,slots=original['host_bytes'],original['slots']
        assert host.shape==experts.shape and len(slots)==48 and (host==0).sum()==ready['fixed_experts']
        assert np.array_equal(host[host!=0],experts[host!=0])
        host_masks=[format(sum(1<<i for i,v in enumerate(row) if v),'096x') for row in host]
    return dict(checkpoint=load(ledger)['revision'],sources={p.name:digest(p) for p in (ledger,encoding,headers/'config.json',placement)},
                host_expert_masks=host_masks,retained_slots_by_layer=slots.tolist(),
                expert_bytes_by_layer=experts[:,0].tolist(),shared_bytes_by_layer=dense.tolist(),output_head=head)

def price(records,layout,device_rate,host_rate):
    layers=layout['expert_bytes_by_layer']; dense=sum(layout['shared_bytes_by_layer']);head=layout['output_head']['lower_bytes']
    late=records[-30:]; assert len(records)==63 and len(late)==30
    samples=[]
    for row in late:
        tokens=sorted(row['expert_routes']); assert [p for p,_ in tokens]==list(range(48))
        distinct=0; repeated=0; uses=0
        for layer,ids in tokens:
            assert len(ids)==32 and all(len(set(ids[i:i+8]))==8 for i in range(0,32,8))
            exclusive=len(set(ids)); uses+=exclusive
            distinct+=layers[layer]*exclusive; repeated+=layers[layer]*32
        host=row['counters']['expert_upload_bytes'];assert host>0
        dev_ms=(distinct+dense+head)/device_rate/1e6;host_ms=host/host_rate/1e6
        samples.append(dict(expert_uses=uses,distinct_expert_bytes=distinct,unshared_expert_bytes=repeated,
                            avoidable_repeat_bytes=repeated-distinct,actual_host_upload_bytes=host,device_read_ms=dev_ms,
                            host_copy_ms=host_ms,ideal_overlap_ms=max(dev_ms,host_ms)))
    av={k:mean(row[k] for row in samples) for k in samples[0]}
    sys.path.insert(0,str(SHORT/'kv-c4-k8v5/cache-retention'))
    from oracle import min_reads
    host_masks=[int(mask,16) for mask in layout['host_expert_masks']]
    sets=[dict(row['expert_routes']) for row in late]
    oracle_bytes={}
    for start in ('cold','warm'):
        total=0
        for layer,(mask,cap,size) in enumerate(zip(host_masks,layout['retained_slots_by_layer'],layers,strict=True)):
            grants=[{expert for expert in step[layer] if mask >> expert & 1} for step in sets]
            total+=min_reads(grants,cap,warm=start=='warm')*size
        oracle_bytes[start]=total/len(sets)
    assert oracle_bytes['warm'] <= oracle_bytes['cold']
    best=oracle_bytes['warm']; best_ms=max(av['device_read_ms'],best/host_rate/1e6)
    return dict(late_steps=30,mean_per_step=av,retained_slots=sum(layout['retained_slots_by_layer']),
                future_aware_mean_host_bytes=oracle_bytes,ideal_warm_aggregate_at_mean_service=4000/best_ms,
                future_aware_assumptions='Every fixed expert remains on the GPU, all resident slots can begin optimally warm, eviction sees the next 30 grants, every miss can bypass the cache, and model weight reads and PCIe service can overlap across all layers. Per-user and per-step timing variation omitted in this mean-service bound.', expert_weight_reuse_fraction=av['avoidable_repeat_bytes']/av['unshared_expert_bytes'],
                conditional_aggregate_tok_s=4000/av['ideal_overlap_ms'],
                scope='Four users, one read per unique weight per step, no cross-step device caching, measured sequential device and host rates, perfect global overlap. Excludes KV and activation traffic, device writes, CPU packing, launch overhead and arithmetic. Expert selections are shared by identity. Actual memory transactions may differ.')

def analyze(report, archive):
    capture=report['route_capture']; assert capture['archive_sha256']==digest(archive)
    layout=load(HERE/'weight-layout.json');bw=SHORT/'device-read-bandwidth/device-bandwidth.json';limits=SHORT/'c4-q8-joint-shortlist/qualified-limits.json'
    assert layout['checkpoint']==report['checkpoint']==load(limits)['checkpoint']
    io=load(limits)['arms']['joint_shortlist_decay']['host_copy']['registered_host_copy_replay']['rate_GB_s']
    rates=max(load(bw)['median_read_GB_s'].values()); rec=json.loads(gzip.decompress(archive.read_bytes()))
    return dict(package_sha256=report['package_sha256'],archive_sha256=digest(archive),layout_sha256=digest(HERE/'weight-layout.json'),
                device_probe_sha256=digest(bw),link_report_sha256=digest(limits),timed_matching_grants=capture['timed_matching_grants'],
                device_GB_s=rates,link_GB_s=io,**price(rec,layout,rates,io))

if __name__=='__main__':
    if sys.argv[1:] == ['layout']:
        result=make_layout(SHORT.parent)
    else:
        result=analyze(load(HERE/'c4-host-packs.json'),HERE/'expert-routes.json.gz')
    print(json.dumps(result,indent=2))
