"""Freeze the layer-zero projection suite and extract the solo control kernel from its exact commit."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def fetch_gate(headers, ledger, scans, dest):
    tensor = "model.llm.layers.0.attn.gate_attn.weight"
    shard = "model-00001.safetensors"
    metadata = headers / (shard + ".metadata")
    assert (
        fingerprint(metadata) == ledger["objects"][shard]["metadata_sha256"]
        and fingerprint(headers / "model.safetensors.index.json")
        == ledger["publisher_index_sha256"]
    )
    assert read(headers / "model.safetensors.index.json")["weight_map"][tensor] == shard
    raw = metadata.read_bytes()
    payload = int.from_bytes(raw[:8], "little") + 8
    entry = json.loads(raw[8:payload])[tensor]
    assert entry["dtype"] == "BF16" and entry["shape"] == [6144, 4608]
    lo, hi = [payload + d for d in entry["data_offsets"]]
    url = f"https://huggingface.co/mel-bw/Inkling-2-Small-EXL3-3.17bpw/resolve/{ledger['revision']}/{shard}"
    path = dest / "gate.bf16"
    check = dest / "gate-source.json"
    if not (
        check.is_file()
        and path.is_file()
        and read(check)["source_sha256"] == fingerprint(path)
    ):
        with urlopen(
            Request(
                url + f"?memra_solo_gate={lo}",
                headers={
                    "Range": f"bytes={lo}-{hi - 1}",
                    "Accept-Encoding": "identity",
                },
            ),
            timeout=120,
        ) as resp:
            assert (
                resp.status == 206
                and resp.headers["Content-Range"]
                == f"bytes {lo}-{hi - 1}/{ledger['objects'][shard]['bytes']}"
            )
            data = resp.read()
            assert len(data) == hi - lo
            path.write_bytes(data)
    stats = scans["rows"][tensor]
    assert stats["raw_bytes"] == hi - lo
    blocks = stats["descriptor_bytes"] // 8
    receipt = dict(
        name=tensor,
        revision=ledger["revision"],
        source_sha256=fingerprint(path),
        raw_bytes=hi - lo,
        shape=entry["shape"],
        raw_blocks=stats["raw_blocks"],
        packed_blocks=blocks - stats["raw_blocks"],
        representation_bytes=stats["descriptor_bytes"] + stats["data_bytes"],
        shard=shard,
        start=lo,
        end=hi,
        shard_bytes=ledger["objects"][shard]["bytes"],
        metadata_sha256=fingerprint(metadata),
        source_url=url,
    )
    check.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def sources(repo, commit, dest):
    def snapshot(name):
        return subprocess.check_output(
            ["git", "-C", repo, "show", f"{commit}:crates/memra-engine/cu/{name}"]
        )

    raw = snapshot("inkling2_gpu.cu")
    s = raw.decode()

    def between(start, end):
        return s[s.index(start) : s.index(end, s.index(start))]

    jobs = between("#define INK2G_JOBS 8", "// One grid spans disjoint output planes.")
    # The CUDA unit has one kernel with this exact template declaration. Keep its complete source including the closing brace.
    start = s.index("template <int ITERS, bool packed = false>\n__global__")
    end = s.index("\n}\n", start) + 3
    kernel = s[start:end]
    rc = between("int ink2g_rc() {", "// Launch the BF16 decode GEMV")
    launch = between(
        "template <bool packed = false>\nint ink2g_gemv_jobs(", "\n}  // namespace"
    )
    parent = jobs + kernel + "\n" + rc + launch + "\n"
    (dest / "solo_gemv_control.cuh").write_text(parent)
    packing = snapshot("inkling2_bf16_blocks.cuh")
    (dest / "inkling2_bf16_blocks.cuh").write_bytes(packing)
    return dict(
        commit=commit,
        native_source_sha256=sha256(raw).hexdigest(),
        kernel_sha256=sha256(kernel.encode()).hexdigest(),
        extracted_control_sha256=fingerprint(dest / "solo_gemv_control.cuh"),
        packing_reader_sha256=sha256(packing).hexdigest(),
    )


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "sources":
        repo, commit, dest = args
        d = Path(dest)
        d.mkdir(exist_ok=True)
        (d / "native-source.json").write_text(
            json.dumps(sources(repo, commit, d), indent=2) + "\n"
        )
    elif action == "gate":
        headers, ledger, scan, dest = map(Path, args)
        dest.mkdir(exist_ok=True)
        fetch_gate(headers, read(ledger), read(scan), dest)
    else:
        raise ValueError(action)
