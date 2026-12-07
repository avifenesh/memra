"""Run the checked-in Rust planner against every authentic field of two checkpoint banks."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile


def main(native, bank_root, work):
    fixture = json.loads((bank_root/'operator-fixtures.json').read_bytes())
    rev = (work/'native.commit').read_text().strip()
    target = 'crates/memra-engine/src/inkling2_gpu/early_gate.rs'
    source = subprocess.check_output(['git','show',rev+':'+target], cwd=native)
    assert source == (native/target).read_bytes()
    result = {}
    with tempfile.TemporaryDirectory(dir=work) as temp:
        root = Path(temp)
        (root/'early_gate.rs').write_bytes(source)
        (root/'price_host_plan.rs').write_bytes((work/'price_host_plan.rs').read_bytes())
        rustc = Path.home()/'.cargo/bin/rustc'
        subprocess.run([rustc,'--edition=2024','-O',root/'price_host_plan.rs','-o',root/'price'],cwd=native,check=True)
        for bank, metadata in fixture['banks'].items():
            payload = (bank_root/bank).read_bytes()
            assert sha256(payload).hexdigest() == metadata['sha256']
            rows = []
            for i,field in enumerate(metadata['fields']):
                expert = metadata['expert_ids'][i//9]
                role,part = i//3%3,i%3
                assert field['key'].endswith('.experts.%d.%s.%s'%(expert,('w1','w3','w2')[role],('trellis','suh','svh')[part]))
                left,n = field['start'],field['bytes']
                assert sha256(payload[left:left+n]).hexdigest() == field['sha256']
                rows.append('\t'.join(map(str,(expert,role,part,left,n,metadata['bits']))))
            spec = root/'fields.tsv';spec.write_text('\n'.join(rows)+'\n')
            lines = subprocess.check_output([root/'price',bank_root/bank,spec],text=True).splitlines()
            timings = {}
            for line in lines:
                count,layout,cycle,elapsed,prefix,total=line.split('\t')
                assert int(prefix)*3 == int(total)*2 and int(total)*4 == metadata['bytes']*int(count)
                values = timings.setdefault(count+'-'+layout,[])
                assert int(cycle)==len(values)+1
                values.append(int(elapsed)/10000/1e3)
            assert len(timings)==6 and all(len(v)==7 for v in timings.values())
            result[bank]=dict(source_sha256=metadata['sha256'],fields=len(rows),median_us_per_plan={k:median(v) for k,v in timings.items()},round_us=timings)
    return dict(checkpoint=fixture['checkpoint'],native_commit=rev,source_sha256=sha256(source).hexdigest(),banks=result,
                scope='Single-threaded Linux CPU construction and retirement of the additional descriptor and source-span plan. Seven measured rounds of 10,000 plans per shape after warm-up. Copying payload bytes is outside timing; authentic payload equality is checked once per shape.')


if __name__=='__main__':print(json.dumps(main(*(Path(s).resolve() for s in sys.argv[1:])),indent=2))
