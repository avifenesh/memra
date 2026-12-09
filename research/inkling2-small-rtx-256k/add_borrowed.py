import json, sys
src, dst, step, tiers = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = json.load(open(src))
base = d["decode_cache_slots"]
d["borrowed_decode_cache_slots"] = [[b + step * (t + 1) for b in base] for t in range(tiers)]
json.dump(d, open(dst, "w")); print("tiers", len(d["borrowed_decode_cache_slots"]), d["borrowed_decode_cache_slots"][0][:4])
