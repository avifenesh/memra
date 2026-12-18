# FP8 (one global scale) n-gram table -> NVFP4 (e2m1 codes, e4m3 scale per 16, f32 scale2) in one safetensors file.
import json, sys, os, struct, glob, re
import numpy as np, ml_dtypes
from safetensors import safe_open
src_dir, out_path = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(src_dir, 'model-*.safetensors')))
idx = {}
for f in files:
    with safe_open(f, 'np') as h:
        for k in h.keys():
            if 'ngram_embedding' in k: idx[k] = f
stems = sorted({re.sub(r'\.(shard_\d+\.)?weight.*$', '', k) for k in idx})
assert len(stems) == 1, stems
stem = stems[0]
shard_keys = sorted([k for k in idx if re.search(r'shard_\d+\.weight$', k)], key=lambda k: int(re.search(r'shard_(\d+)', k).group(1)))
others = [k for k in idx if k not in shard_keys]
print('stem', stem, 'shards', len(shard_keys), 'others', others, flush=True)
gscale = None
for k in others:
    with safe_open(idx[k], 'np') as h:
        t = h.get_tensor(k)
    print(k, t.dtype, t.shape, t.ravel()[:4], flush=True)
    gscale = float(t.astype(np.float32).ravel()[0])
assert gscale is not None
def read_raw(path, key):
    with open(path, 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]; h = json.loads(fh.read(n))
        m = h[key]; assert m['dtype'] == 'F8_E4M3', m['dtype']
        a, b = m['data_offsets']; fh.seek(8 + n + a)
        return np.frombuffer(fh.read(b - a), np.uint8).reshape(m['shape'])
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], np.float32)
MID = (E2M1[1:] + E2M1[:-1]) / 2
FACTORS = [float(x) for x in os.environ.get('NV4_FACTORS', '1.0').split(',')]
scale2 = np.float32(gscale * 448.0 / (6.0 * 448.0))  # amax bound 448*gscale -> e4m3 range
# shapes first for the header
shapes = []
for k in shard_keys:
    with open(idx[k], 'rb') as fh:
        n = struct.unpack('<Q', fh.read(8))[0]; shapes.append(json.loads(fh.read(n))[k]['shape'])
hdr = {}; off = 0
for i, (r, c) in enumerate(shapes):
    hdr[f'{stem}.shard_{i}.weight'] = dict(dtype='U8', shape=[r, c // 2], data_offsets=[off, off + r * c // 2]); off += r * c // 2
    hdr[f'{stem}.shard_{i}.weight_scale'] = dict(dtype='F8_E4M3', shape=[r, c // 16], data_offsets=[off, off + r * c // 16]); off += r * c // 16
hdr[f'{stem}.weight_scale_2'] = dict(dtype='F32', shape=[1], data_offsets=[off, off + 4]); off += 4
hb = json.dumps(hdr, separators=(',', ':')).encode(); hb += b' ' * ((8 - len(hb) % 8) % 8)
err_num = err_den = 0.0
with open(out_path, 'wb') as out:
    out.write(struct.pack('<Q', len(hb))); out.write(hb)
    for i, k in enumerate(shard_keys):
        raw = read_raw(idx[k], k)
        x = raw.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * np.float32(gscale)
        r, c = x.shape
        xb = x.reshape(r, c // 16, 16)
        amax = np.abs(xb).max(axis=2)
        best_err = None
        for f in FACTORS:
            s = (amax * f / 6.0 / scale2).astype(np.float32)
            s8c = np.clip(s, 0, 448).astype(ml_dtypes.float8_e4m3fn)
            sdc = s8c.astype(np.float32)
            denc = (sdc * scale2)[:, :, None]
            yc = np.where(denc > 0, xb / np.where(denc > 0, denc, 1), 0)
            idc = np.searchsorted(MID, np.minimum(np.abs(yc), 6.0)).astype(np.uint8)
            qc = E2M1[idc] * np.sign(yc)
            errc = ((qc * denc - xb) ** 2).sum(axis=2)
            if best_err is None:
                best_err, s8, idxs, y, denom = errc, s8c, idc, yc, denc
            else:
                m = errc < best_err
                best_err = np.where(m, errc, best_err)
                s8 = np.where(m, s8c.view(np.uint8), s8.view(np.uint8)).view(ml_dtypes.float8_e4m3fn)
                idxs = np.where(m[:, :, None], idc, idxs)
                y = np.where(m[:, :, None], yc, y)
                denom = np.where(m[:, :, None], denc, denom)
        q = E2M1[idxs] * np.sign(y)
        code = idxs | np.where(y < 0, 8, 0).astype(np.uint8)
        code = code.reshape(r, c)
        packed = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
        out.write(packed.tobytes()); out.write(s8.view(np.uint8).tobytes())
        rec = (q * denom).reshape(r, c)
        if i % 16 == 0:
            err_num += float(((rec - x) ** 2).sum()); err_den += float((x ** 2).sum())
            print(f'shard {i}/{len(shard_keys)} rows {r} rel_mse_sofar {err_num/err_den:.5f}', flush=True)
    out.write(np.array([scale2], np.float32).tobytes())
print('done', out_path, os.path.getsize(out_path), 'scale2', float(scale2), 'gscale', gscale, 'rel_mse', err_num / max(err_den, 1e-30))
