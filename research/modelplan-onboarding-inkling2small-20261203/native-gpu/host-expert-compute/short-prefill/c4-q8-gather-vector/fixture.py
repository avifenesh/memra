"""Locate authenticated late-decode spans in the existing immutable host packs."""
from pathlib import Path
from hashlib import sha256
from bisect import bisect_right
import json

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'c4-shard-backing'

def read(path):
    return json.loads(path.read_bytes())

def build():
    capture = SOURCE/'decode-gather/fixture.json'
    fixture = read(capture)
    objects = {}
    source_hashes = {capture.name:sha256(capture.read_bytes()).hexdigest()}
    for role in ('control','candidate'):
        path = SOURCE/role/'host-pack-plan.json'
        plan=read(path)
        assert plan['checkpoint']==fixture['checkpoint']
        source_hashes[role]=sha256(path.read_bytes()).hexdigest()
        for item in plan['objects']:
            if item['file'] in objects:
                assert objects[item['file']]['host_sha256']==item['host_sha256']
            objects[item['file']]=item
    samples=[]
    for name,obj in sorted(objects.items()):
        ranges=obj['ranges']; ends=[hi for _,hi in ranges]; offsets=[];total=0
        for lo,hi in ranges:
            offsets.append(total);total+=hi-lo
        assert total==obj['host_bytes'] and all(y[0]>x[1] for x,y in zip(ranges,ranges[1:]))
        for row in fixture['by_file'][name]['sample']:
            pieces=[]
            for file,lo,hi in row['ranges']:
                idx=bisect_right(ends,lo);left,right=ranges[idx]
                assert file==name and left<=lo<hi<=right
                pieces.append(dict(logical_offset=lo,pack_offset=offsets[idx]+lo-left,bytes=hi-lo))
            assert sum(x['bytes'] for x in pieces)==row['bytes']
            samples.append(dict(file=name,pack=obj['host_sha256'],pack_bytes=total,layer=row['layer'],experts=row['experts'],
                                bytes=row['bytes'],sha256=row['sha256'],pieces=pieces))
    return dict(checkpoint=fixture['checkpoint'],sources=source_hashes,samples=samples,
                source_bytes=sum(r['bytes'] for r in samples),scope='Authenticated late four-user waves spanning 3- and 4-bit expert weights. Transfer bytes come from the original sampled route and do not estimate the live cache hit rate.')

if __name__=='__main__':
    print(json.dumps(build(),indent=2))
