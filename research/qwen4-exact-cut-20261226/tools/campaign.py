"""Run arms under one GPU lease: campaign.py PLAN.json. PLAN: list of
{bin, drafter, cutoff, arm, runs: [{seed, greedy?, only?, limit?, text?}], trace?}. Starts each server once,
warms it with one short request, runs the passes and stops it. Checks the lease time left first."""
import json, os, signal, subprocess, sys, threading, time
gpu = []  # (time, temperature C, SM clock MHz, power W, throttle reasons)
def watch_gpu():
    p = subprocess.Popen(['nvidia-smi', '--query-gpu=temperature.gpu,clocks.sm,power.draw,clocks_event_reasons.active',
                          '--format=csv,noheader,nounits', '-l', '1'], stdout=subprocess.PIPE, text=True)
    for line in p.stdout:
        try: t, c, w, r = [x.strip() for x in line.split(',')]; gpu.append((time.time(), float(t), float(c), float(w), r))
        except ValueError: pass
threading.Thread(target=watch_gpu, daemon=True).start()
def cool(target=60, limit=150):
    """Every timed run starts from the same temperature, or says that it did not."""
    t = time.time()
    while time.time() - t < limit and (not gpu or gpu[-1][1] > target): time.sleep(2)
    return round(time.time() - t)
def heat(t0, t1):
    g = [x for x in gpu if t0 <= x[0] <= t1]
    if not g: return {}
    c = sorted(x[2] for x in g); n = len(g)
    return dict(temp_start=g[0][1], temp_mean=round(sum(x[1] for x in g) / n, 1), temp_max=max(x[1] for x in g), clock_mean=round(sum(c) / n),
                clock_p5=c[n // 20], clock_max=c[-1], power_mean=round(sum(x[3] for x in g) / n, 1), throttled=round(sum(int(x[4], 16) & 0xE8 != 0 for x in g) / n, 2))
R = os.path.expanduser('~/.cache/memra-exact-spec'); plan = json.load(open(sys.argv[1])); out = sys.argv[2]
for a in plan:
    if a.get('trace'): a['trace'] = f"{R}/traces/{os.path.basename(a['trace'])}"
budget = float(sys.argv[3]) * 60; t0 = time.time(); os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
py = sys.executable
N = sum(1 for _ in open(f'{R}/cases.jsonl')); have = {}
if os.path.exists(out):
    for l in open(out):
        r = json.loads(l); k = (r['arm'], r['seed'], r['greedy']); have[k] = have.get(k, 0) + 1
todo = lambda a: [r for r in a['runs'] if have.get((a['arm'], r.get('seed', 1), bool(r.get('greedy'))), 0) < N]
failed = left = 0
# gpulock ends the hold with SIGTERM: unwind, so the server started here is stopped too
signal.signal(signal.SIGTERM, lambda *_: sys.exit('stopped by SIGTERM'))
for k, a in enumerate(plan):
    if not todo(a): print(a['arm'], 'already complete', flush=True); continue
    if a.get('trace'):  # a trace belongs to one server run: start it again as a whole
        a['runs'] = [dict(r, redo=True) for r in a['runs']]
        if os.path.exists(a['trace']): os.remove(a['trace'])
    if time.time() - t0 > budget: left += 1; print('budget reached, not run:', a['arm'], flush=True); continue
    free = int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1]) / 1e6
    if free < 24: print(f"{a['arm']} not started: {free:.0f} GB of host memory available, need 24", flush=True); left += 1; continue
    port = 19571; log = f"{R}/logs/serve-{os.path.basename(sys.argv[1])[:-5]}-{k}-{a['arm']}.log"
    s = subprocess.run(['bash', f'{R}/serve_arm.sh', f"{R}/bin/{a['bin']}", a['drafter'], str(a['cutoff']), str(port), log] + ([a['trace']] if a.get('trace') else []), capture_output=True, text=True, env=dict(os.environ, **a.get('env', {})))
    if s.returncode: print(a['arm'], 'FAILED TO START', s.stderr[-1500:], flush=True); failed += 1; continue
    pid = int(s.stdout.split()[-1]); print(f"{a['arm']} up after {time.time() - t0:.0f} s", flush=True)
    try:
        b = [py, f'{R}/new/bench.py', '--url', f'http://127.0.0.1:{port}', '--cases', f'{R}/cases.jsonl', '--arm', a['arm']]
        subprocess.run(b + ['--out', '/dev/null', '--only', 'math', '--limit', '64'], stdout=subprocess.DEVNULL)
        for r in a['runs'] if a.get('trace') else todo(a):
            if time.time() - t0 > budget: left += 1; print('budget reached, skipped', a['arm'], r, flush=True); continue
            part = out + '.part'; open(part, 'w').close()
            c = b + ['--out', part, '--seed', str(r.get('seed', 1)), '--limit', str(r.get('limit', 0))]
            if r.get('greedy'): c.append('--greedy')
            if r.get('text'): c.append('--text')
            if r.get('only'): c += ['--only', r['only']]
            waited = cool() if not a.get('trace') else 0
            s0 = time.time(); p = subprocess.run(c, capture_output=True, text=True, timeout=900)
            rows = open(part).read(); os.remove(part)
            if p.returncode or rows.count('\n') != N: failed += 1; print(a['arm'], r, 'RUN FAILED', p.stderr[-800:], flush=True); continue
            key = (a['arm'], r.get('seed', 1), bool(r.get('greedy')))
            if have.get(key, 0) < N: open(out, 'a').write(rows); have[key] = N
            h = dict(arm=a['arm'], seed=r.get('seed', 1), greedy=bool(r.get('greedy')), order=k, cooled_s=waited, **heat(s0, time.time()))
            open(out.replace('.jsonl', '.gpu.jsonl'), 'a').write(json.dumps(h) + '\n')
            print(p.stdout.strip() or p.stderr[-800:], '|', h, flush=True)
    finally:
        os.kill(pid, signal.SIGTERM)
        for _ in range(60):
            try: os.kill(pid, 0); time.sleep(0.5)
            except ProcessLookupError: break
print(f'done in {time.time() - t0:.0f} s', flush=True)
sys.exit(3 if failed else 4 if left else 0)
