"""Verify the sealed composition and exercise the new collector on real archived HTTP responses."""

from copy import deepcopy
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import tempfile


class Checked(Exception):
    pass


def check(directory, package):
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    read = lambda path: json.loads(path.read_bytes())
    assert digest(directory/'files.json')==package
    spec=importlib.util.spec_from_file_location('residency_package',directory/'run.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    proof={}

    def trace(frame,event,_):
        source=Path(frame.f_code.co_filename)
        if event!='return' or frame.f_code.co_name!='<module>' or source.name!='focused_serving.py' or source.parent.name!='runtime' or frame.f_globals.get('__name__')=='cache_control': return
        runtime=source.parent; m=frame.f_globals
        assert digest(source)==digest(directory/'focused_serving.py') and m['natural_grades'] is sys.modules['cache_control'].natural_grades
        pinned=read(runtime/'pinned-result.json'); baseline=read(runtime/'parent-result.json')['arms']['q8']; manifest=read(runtime/'files.json')
        assert digest(runtime/'pinned_serving.py')==digest(directory/'pinned_serving.py')
        assert digest(runtime/'visit-retention.native')==pinned['build']['binary_sha256']
        full=runtime.parent.parent.parent/'results'/('memra-mel-c4-q8-pinned-retained-'+module.PINNED[:16])/pinned['directory']
        ids=baseline['rounds'][0]['generated_ids'];protocol=read(runtime/'armed.json');members=[{'case':c,'tokens':[0]*n} for c,n in zip(protocol['cases'],[len(ids[k]) for k in protocol['cases']],strict=True)]
        checked=[]
        for i,row in enumerate(pinned['trial']['rounds']):
            if row['arm']!='pinned': continue
            folder=full/f"projection-{i+2}-pinned";raw=read(folder/'http-result.json')
            turns=folder/'turns.jsonl'; assert digest(turns)==raw['client_turns_sha256']
            for line in turns.read_text().splitlines():
                sent=json.loads(line)
                if 'session' in sent: raw['users'][sent['session']]['sent_s']=sent['sent']
            lengths={slot:length for slot,length in row['decode_profile'][0]['positions']}
            for member in members: member['tokens']=[0]*lengths[raw['users'][member['case']]['slot']]
            fresh=m['workload'](raw,folder,members,ids)
            assert fresh['exact_paths'] and all(fresh[k]==row[k] for k in ('http_result_sha256','late_expert_upload_bytes','continuation_aggregate_tok_s','ttft_p50_s','generated_ids'))
            checked.append(fresh)
        assert len(checked)==2
        gold={'heads':baseline['heads'],'natural_cases':pinned['trial']['answer_grades']['cases']}
        quality=m['quality_gate'](pinned['trial']['heads'],pinned['trial']['answer_grades'],checked,gold)
        assert quality['preserved'] and quality['exact_uncertain_heads']==10
        heads=deepcopy(pinned['trial']['heads']); uncertain=next(k for k,v in gold['heads'].items() if v['control_top_probability']<=0.9); heads[uncertain]['sha256']='changed'
        assert not m['quality_gate'](heads,pinned['trial']['answer_grades'],checked,gold)['preserved']
        grade=deepcopy(pinned['trial']['answer_grades']);grade['cases'][next(iter(grade['cases']))]['answer']='changed'
        assert not m['quality_gate'](pinned['trial']['heads'],grade,checked,gold)['preserved']
        checked[0]['exact_paths']=False;assert not m['quality_gate'](pinned['trial']['heads'],pinned['trial']['answer_grades'],checked,gold)['preserved']
        with tempfile.TemporaryDirectory() as temp:
            view=m['view'](runtime,Path(temp),True);proof_stage=read(runtime/'candidate-stage-check.json');p=read(view/'staged-placement.json');policy=read(view/'expert-policy.json')
            assert digest(view/'staged-placement.json')==proof_stage['candidate_placement_sha256'] and p['device_resident_ids']==policy['device_resident_ids']
            assert sum(map(len,policy['device_resident_ids']))==6275 and sum(policy['borrowed_decode_cache_slots'][-1])==765
            assert read(view/'extent-stages.json')['policy_sha256']==digest(view/'trained-weights.json')
        proof.update(package_sha256=package, composed_manifest_sha256=digest(runtime/'files.json'),native_sha256=digest(runtime/'visit-retention.native'),
                     driver_sha256=digest(source),loader_views_verified=2, real_pinned_http_bursts=len(checked),timed_output_tokens=240,
                     exact_heads=quality['exact_heads'],exact_uncertain_heads=quality['exact_uncertain_heads'],negative_quality_cases=3)
        raise Checked
    try:
        with tempfile.TemporaryDirectory() as tmp:
            sys.setprofile(trace);module.main(package,Path(tmp))
    except Checked: pass
    finally: sys.setprofile(None)
    assert proof
    return proof


if __name__=='__main__': print(json.dumps(check(Path(sys.argv[1]),sys.argv[2]),indent=2))
