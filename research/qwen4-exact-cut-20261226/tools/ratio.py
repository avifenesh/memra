
import sys,os,numpy as np
R=os.path.expanduser('~/.cache/memra-exact-spec'); sys.path.insert(0,R+'/new'); import policy
for d,c0 in (('agentic',.6),('radixark',.3)):
    D=policy.load(f'{R}/traces/full-after-{d}.jsonl')
    S=np.cumsum(np.cumprod(D[...,0],1),1); Q=np.cumprod(D[...,1],1); grid=[0,.1,.2,.3,.4,.5,.55,.6,.7,.8,.9]
    for ratio in (2.6,3,4,5,6,8):
        v=[]
        for c in grid:
            k=Q>=c; k[:,0]=True; m=np.cumprod(k,1).sum(1); v.append((1+S[np.arange(len(D)),m-1]).sum()/(ratio+m+1).sum())
        b=v[grid.index(c0)]; print(d,'base/row',ratio,' '.join(f'{c}:{100*(x/b-1):+.1f}' for c,x in zip(grid,v)),'best',grid[int(np.argmax(v))])
