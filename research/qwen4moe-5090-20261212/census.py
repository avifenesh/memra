import json, struct, sys, os, glob, collections, re
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    for k, v in h.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]
        rows.append((k, v["dtype"], tuple(v["shape"]), b - a, os.path.basename(f)))
with open(sys.argv[2], "w") as out:
    for r in rows: out.write("\t".join([r[0], r[1], "x".join(map(str, r[2])), str(r[3]), r[4]]) + "\n")
# group by class: replace layer index digits
cls = collections.OrderedDict()
for k, dt, sh, nb, _ in rows:
    c = re.sub(r"\.(\d+)\.", ".N.", k)
    c = re.sub(r"\.N\.(gate_proj|up_proj|down_proj)", ".N.\\1", c)
    e = cls.setdefault((c, dt), [0, 0, sh])
    e[0] += 1; e[1] += nb
tot = sum(r[3] for r in rows)
print("tensors", len(rows), "bytes", tot, "GiB %.2f" % (tot / 2**30))
buckets = collections.Counter()
for (c, dt), (n, nb, sh) in cls.items():
    b = "experts" if ".experts." in c else "ngram" if "ngram" in c else "mtp" if c.startswith("mtp") or ".mtp." in c else "visual" if "visual" in c else "other"
    buckets[b] += nb
for b, nb in buckets.most_common(): print("bucket", b, "GiB %.2f" % (nb / 2**30))
for (c, dt), (n, nb, sh) in sorted(cls.items(), key=lambda x: -x[1][1])[:80]:
    print("%6d %-8s %10.3f GiB  %-24s %s" % (n, dt, nb / 2**30, "x".join(map(str, sh)), c))
