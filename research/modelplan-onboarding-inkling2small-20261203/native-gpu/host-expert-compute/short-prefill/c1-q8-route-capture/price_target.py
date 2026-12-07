"""Price solo and four-user target steps against the measured per-layer traffic and compute."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
from statistics import mean

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent
sys.path.insert(0,str(SHORT/'c4-q8-scaling'))
from route_budget import events,price_window


def read(path):return json.loads(path.read_bytes())


def solo_windows(rate):
    folder=SHORT/'c1-q8-solo-projections'
    records=read(folder/'c1-trace.json')['activity']; proof=read(folder/'expert-window-source.json')
    data=gzip.decompress((folder/'expert-windows.tsv.gz').read_bytes()); assert sha256(data).hexdigest()==proof['extracted']
    regions=read(folder/'expert-windows.json'); assert proof['full']==regions['source_activity_sha256']==records['activity_sha256']
    marked={w['marker']:w for w in regions['windows']};history=events(data)
    return [price_window(s,marked[s['marker']],history,{'registered_host_copy_replay':rate}) for s in records['steps'] if s['arm']=='tuned']


def step_ms(window, rate, kernel_fraction, transfer_fraction):
    return kernel_fraction*window['kernels_outside_routed_windows_ms']+sum(max(
        kernel_fraction*layer['routed_kernels_ms'], transfer_fraction*layer['expert_bytes']/(rate*1e6)) for layer in window['layers'])


def price(windows,users,target,rate):
    deadline=1000*users/target
    points=[]
    for multiplier in (1.0,1.1,1.25,1.5,2.0,3.0):
        fraction=1/multiplier
        cost=lambda transfer: mean(step_ms(w,rate,fraction,transfer) for w in windows)
        full=cost(1.0); zero=cost(0.0)
        retain=None
        if zero<=deadline:
            lo,hi=0.,1.
            for _ in range(48):
                middle=(lo+hi)*0.5
                if cost(middle)<=deadline:lo=middle
                else:hi=middle
            retain=lo
            assert cost(retain)<=deadline+1e-8 and (hi-lo<1e-12)
        points.append(dict(kernel_speedup=multiplier,unchanged_traffic_ms=full,zero_traffic_ms=zero,
                           uniform_removed_fraction_needed=None if retain is None else 1.-retain))
    for w in windows:
        assert abs(step_ms(w,rate,1.,1.)-w['optimistic_step_ms']['registered_host_copy_replay'])<1e-6
        assert abs(step_ms(w,rate,1.,0.)-w['kernel_only_ms'])<1e-6
    layer_benefits=[]
    for i in range(48):
        layers=[w['layers'][i] for w in windows]
        assert all(l['layer']==i for l in layers)
        benefit=mean(max(0,l['expert_bytes']/(rate*1e6)-l['routed_kernels_ms']) for l in layers)
        layer_benefits.append(dict(layer=i,possible_ms_if_entire_layer_resident=benefit))
    ranked=sorted(layer_benefits,key=lambda x:-x['possible_ms_if_entire_layer_resident'])
    total=sum(l['possible_ms_if_entire_layer_resident'] for l in ranked)
    assert abs(total-(points[0]['unchanged_traffic_ms']-points[0]['zero_traffic_ms']))<1e-6
    return dict(marked_grants=len(windows),target_tok_s=target,deadline_ms=deadline,points=points,
                ranked_layers=ranked,exposed_link_ms=total,top_eight_exposure_fraction=sum(l['possible_ms_if_entire_layer_resident'] for l in ranked[:8])/total)


if __name__=='__main__':
    joint=read(SHORT/'c4-q8-joint-shortlist/joint-ceiling.json');rate=joint['rates_GB_s']['registered_host_copy_replay']
    solo=solo_windows(rate);four=joint['windows']['joint_shortlist_decay']
    assert len(solo)==4 and len(four)==2
    print(json.dumps(dict(checkpoint=joint['checkpoint'],registered_GB_s=rate,solo=price(solo,1,40,rate),four=price(four,4,100,rate),
        scope='Mean marked-step service with perfect overlap inside each layer, preserved layer dependencies, registered bulk PCIe service, zero CPU and submission overhead, and uniform kernel and traffic scaling across layers. A necessary reduction in this scenario is not an attainable end-to-end rate. The layer ranking uses each layer’s marginal exposed PCIe time at the current kernel speed.'),indent=2))
