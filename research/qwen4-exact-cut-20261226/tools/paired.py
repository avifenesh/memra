
"""Paired per prompt. For each prompt: mean over seeds of log(decode tok/s) in arm B minus arm A, same seeds in both.
95% interval: Student t over prompts, and a bootstrap over prompts. Also the seed-to-seed spread of the whole-set difference."""
import json,glob,math,os,sys,collections
import numpy as np
from scipy import stats
R=os.path.expanduser('~/.cache/memra-exact-spec/results/')
D=collections.defaultdict(dict)
for f in sorted(glob.glob(R+'plan*.jsonl')):
    if 'gpu' in f: continue
    tag='short-' if 'plan9' in f else ''
    for l in open(f):
        r=json.loads(l); D[(tag+r['arm'],r['greedy'])][(r['name'],r['seed'])]=r
rate=lambda r:math.log((r['n']-1)/r['decode_s'])
def cmp(a,b,label,greedy=False,sel=lambda r:True,metric=rate):
    A,B=D[(a,greedy)],D[(b,greedy)]; K=[k for k in A if k in B and sel(A[k]) and sel(B[k])]
    if not K: print(label,'no pairs'); return
    names=sorted({k[0] for k in K}); seeds=sorted({k[1] for k in K})
    d=np.array([np.mean([metric(B[k])-metric(A[k]) for k in K if k[0]==n]) for n in names])
    m=d.mean(); se=d.std(ddof=1)/math.sqrt(len(d)) if len(d)>1 else float('nan'); t=stats.t.ppf(.975,len(d)-1) if len(d)>1 else float('nan')
    rng=np.random.default_rng(1); bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(20000)]
    pc=lambda x:100*(math.exp(x)-1)
    per=[pc(np.mean([metric(B[k])-metric(A[k]) for k in K if k[1]==s])) for s in seeds]
    ga=math.exp(np.mean([metric(A[k]) for k in K])); gb=math.exp(np.mean([metric(B[k]) for k in K]))
    print(f'{label}: prompts {len(d)} seeds {seeds} | {ga:.2f} -> {gb:.2f} | {pc(m):+.2f}% [{pc(m-t*se):+.2f}, {pc(m+t*se):+.2f}] boot [{pc(np.percentile(bs,2.5)):+.2f}, {pc(np.percentile(bs,97.5)):+.2f}] | per seed '+' '.join(f'{x:+.2f}' for x in per))
tpr=lambda r:math.log(r['n']/r['spec']['rounds'])
mpr=lambda r:math.log(1000*r['decode_s']/r['spec']['rounds'])
dr=lambda r:bool(r['spec'].get('rounds'))
for a,b,l in [('before-agentic-0.6','after-agentic-0.6','DFlash2 fine-tuned 0.6, fix'),('before-radixark-0.3','after-radixark-0.3','DFlash2 published 0.3, fix'),
              ('before-tether-0.2','after-tether-0.2','Tether 0.2, fix, all'),('main-agentic-0.6','before-agentic-0.6','main vs moved code'),
              ('after-agentic-0.6','after-agentic-0.8','fine-tuned 0.6 -> 0.8'),('after-radixark-0.3','after-radixark-0.55','published 0.3 -> 0.55'),
              ('after-tether-0.2','after-tether-0.1','Tether 0.2 -> 0.1, all'),('match-agentic-0.6','after-agentic-0.6','SPEC_RS=0 -> soft drafts')]:
    cmp(a,b,l+' tok/s')
    if 'tether' not in a:
        cmp(a,b,'   tokens/round',metric=tpr); cmp(a,b,'   ms/round',metric=mpr)
    if ('%s'%a,True) in D and (b,True) in D: cmp(a,b,'   greedy tok/s',True)
cmp('before-tether-0.2','after-tether-0.2','Tether drafted requests only',sel=dr); cmp('before-tether-0.2','after-tether-0.2','Tether side-slot requests (plain)',sel=lambda r:not dr(r))
cmp('after-tether-0.2','after-tether-0.1','Tether 0.2->0.1 drafted only',sel=dr); cmp('after-tether-0.2','after-tether-0.1','Tether 0.2->0.1 plain only',sel=lambda r:not dr(r))
for g in (False,True):
    if ('short-before-tether-0.2',g) in D and ('short-after-tether-0.2',g) in D:
        cmp('short-before-tether-0.2','short-after-tether-0.2','SHORT Tether fix tok/s'+(' greedy' if g else ''),g); cmp('short-before-tether-0.2','short-after-tether-0.2','   tokens/round',g,metric=tpr); cmp('short-before-tether-0.2','short-after-tether-0.2','   ms/round',g,metric=mpr)
        for s in ('before','after'):
            x=D[(f'short-{s}-tether-0.2',g)].values(); print('  ',s,'drafted',sum(map(dr,x)),'of',len(x))
A,B=D.get(('short-before-tether-0.2',True)),D.get(('short-after-tether-0.2',True))
if A and B: print('short greedy identical',sum(A[k]['sha']==B[k]['sha'] for k in A if k in B),'of',len(A))
G={a:v for (a,g),v in D.items() if g}
if A: print('short greedy vs DFlash2 greedy', sum(A[k]['sha']==G['after-agentic-0.6'][k]['sha'] for k in A),'of',len(A))
# noise floor: same arm, seeds 1-3 vs others
