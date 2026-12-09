import json
hints = json.load(open('/data/workspace/bench/decode-transition-hints.json'))
pol = json.load(open('/data/workspace/bench/policy_70g.json'))
fixed = [set(x) for x in pol['device_resident_ids']]
prio = [[(-1.0 if e in fixed[l] else sum(x >> 16 for x in hints['layers'][l][e]) + 1e-3) for e in range(384)] for l in range(48)]
json.dump({"counts": prio}, open('/data/workspace/bench/prio_dyn.json', 'w')); print('ok')
