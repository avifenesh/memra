"""KL(ref || test) and top-1 agreement over teacher-forced logits dumps (f32 [rows, vocab])."""
import json, sys
import numpy as np
pairs = json.load(open(sys.argv[1]))  # [[ref_path, test_path, vocab], ...]
kls, agree, n = [], 0, 0
for ref, test, vocab in pairs:
    a = np.memmap(ref, dtype=np.float32, mode="r").reshape(-1, vocab)
    b = np.memmap(test, dtype=np.float32, mode="r").reshape(-1, vocab)
    for i in range(0, a.shape[0], 16):
        x = np.asarray(a[i:i + 16], dtype=np.float64); y = np.asarray(b[i:i + 16], dtype=np.float64)
        lx = x - x.max(1, keepdims=True); lx -= np.log(np.exp(lx).sum(1, keepdims=True))
        ly = y - y.max(1, keepdims=True); ly -= np.log(np.exp(ly).sum(1, keepdims=True))
        with np.errstate(invalid="ignore"):
            terms = np.exp(lx) * (lx - ly)
        terms[~np.isfinite(lx)] = 0.0
        kls.extend(terms.sum(1).tolist())
        agree += int((x.argmax(1) == y.argmax(1)).sum()); n += x.shape[0]
k = np.array(kls)
print(json.dumps(dict(rows=n, kl_mean=float(k.mean()), kl_p99=float(np.quantile(k, 0.99)), kl_max=float(k.max()), top1_pct=100 * agree / n)))
