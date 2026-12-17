import struct,sys,json,math
def rd(p):
    v=[]
    for l in open(p):
        if l.startswith('logit\t'):
            _,i,h=l.split('\t'); v.append(struct.unpack('<f',struct.pack('<I',int(h,16)))[0])
    return v
a=rd(sys.argv[1]); b=rd(sys.argv[2])
n=len(a); assert n==len(b)
diff=[abs(x-y) for x,y in zip(a,b)]
am=max(range(n),key=lambda i:a[i]); bm=max(range(n),key=lambda i:b[i])
ta=sorted(range(n),key=lambda i:-a[i])[:10]; tb=sorted(range(n),key=lambda i:-b[i])[:10]
ref_abs=[abs(x) for x in a]
need=[d/(1+r) for d,r in zip(diff,ref_abs)]  # smallest t with d <= t + t*|ref|
viol=lambda at,rt: sum(1 for d,r in zip(diff,ref_abs) if d>at+rt*r)
print(json.dumps(dict(vocab=n, argmax=(am,bm), top10_equal=ta==tb, max_abs=max(diff), mean_abs=sum(diff)/n,
  max_ref_abs=max(ref_abs), max_logit=(a[am],b[bm]),
  min_equal_band=max(need), violations_at_1e5=viol(1e-5,1e-5), violations_at_3e5=viol(3e-5,3e-5),
  violations_at_1e4=viol(1e-4,1e-4)), indent=1))
