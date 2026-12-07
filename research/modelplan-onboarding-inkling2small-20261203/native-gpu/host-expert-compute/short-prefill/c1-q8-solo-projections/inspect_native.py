"""Read native SM120a resource use and compare selected instructions with the operator trial."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys


def inspect(binary, measured):
    tool='/usr/local/cuda-13.1/bin/cuobjdump'
    resource=subprocess.check_output([tool,'--dump-resource-usage',binary],text=True)
    operators=json.loads(measured.read_bytes())['kernels']
    symbols=re.findall(r'Function (\S*ink2g_solo_bf16_kernelILi(\d+)ELi(\d+)EE\S*):\s*\n([^\n]+)',resource)
    assert len(symbols)==2 and {(rows,warps) for _,rows,warps,_ in symbols}=={('4','2'),('2','4')}
    output={}
    for symbol,rows,warps,values in symbols:
        use = {name:int(amount) for name,amount in re.findall(r'(REG|STACK|LOCAL|SHARED):(\d+)',values)}
        assert use['LOCAL']==use['STACK']==0
        sass=subprocess.run([tool,'--dump-sass','--function',symbol,binary],check=True,capture_output=True,text=True).stdout
        ops=Counter(re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\b',sass)); assert ops['FFMA']>0
        name=f'k4608_r{rows}_w{warps}_transpose1_pair1'
        subset={k:v for k,v in sorted(ops.items()) if k.startswith(('LDS','STS','LDG','LDC','FFMA','FADD','LDL','STL'))}
        reference=operators[name]
        observed = reference['memory_and_fp32']
        changed = {op: [observed.get(op,0),subset.get(op,0)] for op in sorted(set(observed)|set(subset))
                   if observed.get(op,0)!=subset.get(op,0)}
        assert all(op.startswith('LDC') for op in changed), changed
        output[name]=dict(resources=use,static_instructions=sum(ops.values()),memory_and_fp32=subset,
                          differing_memory_or_fp32_opcodes=changed,
                          same_memory_and_fp32_counts=subset==reference['memory_and_fp32'],
                          operator_static_instructions=reference['static_instructions'])
    return dict(binary_sha256=sha256(binary.read_bytes()).hexdigest(),operator_report_sha256=sha256(measured.read_bytes()).hexdigest(),
                kernels=output,scope='Offline disassembly of the linked native binary for SM120a. Counts are static; the serving crossover measures runtime and quality.')


if __name__=='__main__':
    print(json.dumps(inspect(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
