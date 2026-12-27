
"""Exactness on real text, per file: (1) surprisal minus entropy, (2) the fault's own direction: log q of the
emitted token (drafter's uncut row) minus its mean under the target row, for slots with a drafted row.
Slot 0 is left out of (2): whether a lookup round is skipped depends on its draw, so its term is not centred.
Under an exact sampler each term is a martingale difference given the past, so sum / sqrt(sum of variances) is N(0,1)."""
import json,math,sys
for f in sys.argv[1:]:
    A=[0,0.,0.]; C=[0,0.,0.]
    for line in open(f):
        r=json.loads(line)
        q=r.get('q')
        for i,y in enumerate(r['out']):
            p=dict(map(tuple,r['p'][i])); z=sum(p.values()); p={k:v/z for k,v in p.items()}
            def add(T,g):
                m=sum(p[k]*g(k) for k in p); v=sum(p[k]*g(k)**2 for k in p)-m*m
                if v>1e-12: T[0]+=1; T[1]+=g(y)-m; T[2]+=v
            add(A,lambda k:-math.log(p[k]))
            if q and i<len(q) and r['sent']==r['path'][:len(r['sent'])]:
                Q=dict(map(tuple,q[i]))
                if i>=1: add(C,lambda k:Q.get(k,0.0))
    o=[f.split('/')[-1][:-6]]
    for n,T in (('surprisal-entropy',A),('q-tilt slots>=1',C)):
        o.append(f"{n}: n {T[0]} mean {T[1]/max(T[0],1):+.5f} se {math.sqrt(T[2])/max(T[0],1):.5f} z {T[1]/math.sqrt(T[2]) if T[2] else 0:+.2f}")
    print(' | '.join(o),flush=True)
