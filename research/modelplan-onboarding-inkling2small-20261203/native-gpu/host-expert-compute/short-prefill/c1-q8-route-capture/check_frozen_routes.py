"""Compare a cold solo replay of frozen routing with qualified Memra traffic receipts."""
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import numpy as np

HERE=Path(__file__).resolve().parent
SHORT=HERE.parent

def read(path):
    return json.loads(path.read_bytes())


def check():
    folder=SHORT/'c1-q8-solo-projections'
    archive=SHORT/'kv-c4-k8v5/cache-retention/c4-retention-routes.npz'
    layout=read(SHORT/'c4-q8-host-packs/weight-layout.json')
    fixture=read(SHORT/'c4-shard-backing/decode-gather/fixture.json')
    report=read(folder/'c1-trace.json')
    proof=read(folder/'original-client-check.json')
    assert proof['report_sha256']==sha256((folder/'c1-trace.json').read_bytes()).hexdigest()
    policy_path=SHORT/'retained-transfer/divergence/native-visits/host-budget-layout-90/policy.json'
    assert sha256(policy_path.read_bytes()).hexdigest()==fixture['policy_sha256']==read(SHORT/'kv-c4-k8v5/kv-serving.json')['policy_sha256']
    policy=read(policy_path)
    assert sha256(archive.read_bytes()).hexdigest()==layout['sources'][archive.name]
    assert layout['checkpoint']==fixture['checkpoint']==report['checkpoint']
    qualified=report['rounds'][1];assert qualified['arm']=='tuned'
    cases={case['case']:case for case in qualified['cases']}
    with np.load(archive,allow_pickle=False) as data:
        index=data['names'].tolist().index(fixture['route_window'])
        routes=data['rows'][data['indexes'][index]].transpose(0,2,1,3)
        assert routes.shape==(63,48,4,8) and sha256(routes.astype('<u4').tobytes()).hexdigest()==fixture['route_sha256']
        host=data['host_bytes']; capacity=data['slots'].tolist()
        assert capacity==policy['borrowed_decode_cache_slots'][-1] and sum(capacity)==426
        for layer,fixed in enumerate(policy['device_resident_ids']):
            assert list(np.flatnonzero(host[layer]==0))==sorted(fixed)
        records={}
        for user,name in enumerate(fixture['cohort']):
            owners=[OrderedDict() for _ in capacity]; output=[]
            for grant, (layers, step) in enumerate(zip(routes[:,:,user,:],cases[name]['steps'],strict=True),1):
                moved=misses=0
                for layer, ranks in enumerate(layers.tolist()):
                    assert len(set(ranks))==8
                    live=owners[layer]
                    for expert in ranks:
                        size=int(host[layer,expert])
                        if not size:continue
                        if expert in live:
                            live.move_to_end(expert);continue
                        moved+=size;misses+=1
                        if len(live)==capacity[layer]:
                            victim=next((key for key in live if key not in ranks),None)
                            if victim is None:continue
                            del live[victim]
                        live[expert]=None
                measured=step['counts']; observed=measured['expert_upload_bytes']
                assert measured['expert_cache_hits']+measured['expert_cache_misses']==384
                output.append(dict(grant=grant,replay_bytes=moved,measured_bytes=observed,matches=moved==observed and misses==measured['expert_cache_misses']))
            records[name]=dict(all_matches=sum(row['matches'] for row in output),late_matches=sum(row['matches'] for row in output[-30:]),
                late_mean_replay_bytes=mean(row['replay_bytes'] for row in output[-30:]),late_mean_observed_bytes=mean(row['measured_bytes'] for row in output[-30:]))
    return dict(checkpoint=report['checkpoint'],cohort=fixture['cohort'],policy_sha256=fixture['policy_sha256'],route_sha256=fixture['route_sha256'],
                report_sha256=proof['report_sha256'],cases=records,matched_grants=sum(v['all_matches'] for v in records.values()),
                matched_late_grants=sum(v['late_matches'] for v in records.values()),total_grants=252,total_late_grants=120,
                scope='Frozen synchronous router rows, selected cohort and checkpoint, matching 6614 fixed experts and maximum 426 slots, initially empty. Serving prefill can populate slots and live routing can differ. Matching native bytes and misses is necessary but does not identify the experts. Do not attribute replay savings to live requests without runtime routes.')

if __name__=='__main__':print(json.dumps(check(),indent=2))
