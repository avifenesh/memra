"""Rotate only byte-verified, redownloadable HF cache entries between GPU trials."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_url, snapshot_download


SOURCES = {
    "gguf-nvfp4": ("Avifenesh/Qwen4-35B-A3B-NVFP4-MTP-GGUF", "d4f192729ee950ed90ce04a74d0ae70f7040e70d", [
        "Qwen4-35B-A3B-NVFP4-Q6K.gguf", "Qwen4-35B-A3B-ngram-table-Q8_0.gguf",
        "mtp-Qwen4-35B-A3B-NVFP4-Q4K.gguf"]),
    "ninfer-4090": ("jgamboa/Qwen4-35B-A3B-NInfer-4090", "f0dafc983e6e102a3687efdce29674799afa301a", [
        "qwen4_35b_a3b_lowram.ninfer", "qwen4_35b_a3b_lowram.ninfer.part-0001"]),
    "wavecut": ("WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3", "4236d97bc7632ebd85dc76e5044935fcd1b73cf3",
                ["Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"]),
    "wavecut-table": ("WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-all", "a9446c3963b8554bd68befbe3e228de33676c6d6",
                      ["Qwen4-35B-A3B-ngram-table-Q8_0-ninfer-v3.ninfer"]),
    "dflash2": ("RadixArk/Qwen4-35B-A3B-Dflash2", "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
                ["model.safetensors", "config.json"]),
    "qengine-kf4": ("bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine", "93d42a4a509a2ef71987ef459be52c59ba9e51c9", None),
}


def verify(path, size, sha):
    st = path.lstat()
    if path.is_symlink() or not path.is_file() or st.st_size != size:
        raise ValueError(f"unexpected cache entry {path}")
    with path.open("rb") as f:
        if len(sha) == 64:
            actual = hashlib.file_digest(f, "sha256").hexdigest()
        else:
            actual = hashlib.sha1(f"blob {size}\0".encode() + f.read()).hexdigest()
    if actual != sha:
        raise ValueError(f"wrong digest for {path}")
    return st.st_ino, st.st_mtime_ns, st.st_size


def rotate(root, action, key):
    repo, rev, files = SOURCES[key]
    directory = root / key
    if directory.is_symlink():
        raise ValueError(directory)
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    index = {s.rfilename: s for s in info.siblings}
    if info.sha != rev:
        raise ValueError("revision mismatch")
    if files is None:
        files = [k for k in index if k.endswith((".safetensors", ".bin", ".json", ".jinja", ".model"))]
    if action == "fetch":
        needed = sum(index[k].size for k in files if not (directory/k).exists())
        if shutil.disk_usage(root).free < needed + 2 * 2**30:
            raise RuntimeError(f"need {needed} bytes plus 2 GiB reserve")
        snapshot_download(repo, revision=rev, allow_patterns=files, local_dir=directory, max_workers=4)
    verified = {}
    for name in files:
        p = directory / name
        rec = index[name]
        sha = rec.lfs.sha256 if rec.lfs else rec.blob_id
        if action == "evict":
            if not rec.lfs or p.stat().st_nlink != 1 or p.parent != directory:
                raise ValueError(f"not a single cache blob: {p}")
            meta = get_hf_file_metadata(hf_hub_url(repo, name, revision=rev))
            if (meta.commit_hash, meta.size, meta.etag) != (rev, rec.size, sha):
                raise ValueError(f"cannot restore {name}")
            local = directory / ".cache/huggingface/download" / (name+".metadata")
            if local.read_text().splitlines()[:2] != [rev, sha]:
                raise ValueError(f"not a pinned download: {p}")
        verified[p] = verify(p, rec.size, sha)
        print(json.dumps(dict(repo=repo, revision=rev, name=name, size=rec.size, digest=sha)), flush=True)
    if action == "evict":
        for p, stamp in verified.items():
            st = p.lstat()
            if (st.st_ino, st.st_mtime_ns, st.st_size) != stamp:
                raise RuntimeError(f"cache entry changed: {p}")
            p.unlink()
    print(key, action, len(verified), "free GiB", round(shutil.disk_usage(root).free/2**30, 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("action", choices=("verify", "fetch", "evict"))
    parser.add_argument("keys", nargs="+", choices=SOURCES)
    args = parser.parse_args()
    for key in args.keys:
        rotate(args.root, args.action, key)
