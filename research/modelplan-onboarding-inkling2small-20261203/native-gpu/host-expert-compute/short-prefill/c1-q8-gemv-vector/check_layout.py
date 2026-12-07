"""Check every shared address and all vector transfer groups at the two supported input widths."""

from collections import Counter
import json
from pathlib import Path


def degree(vector_offsets):
    words = {v * 4 + c for v in vector_offsets for c in range(4)}
    return max(Counter(w % 32 for w in words).values())


def verify(k):
    groups = k // 16
    pitch = (groups + 7) // 8 * 8 + 2
    placed = [None] * (4 * pitch)
    for v in range(k // 4):
        dest = (v % 4) * pitch + v // 4
        assert placed[dest] is None
        placed[dest] = tuple(range(v * 4, v * 4 + 4))
    for group in range(groups):
        assert sum((placed[q * pitch + group] for q in range(4)), ()) == tuple(
            range(group * 16, group * 16 + 16)
        )
    old_read = max(
        degree([g * 4 + q for g in range(start, start + 8)])
        for q in range(4)
        for start in range(0, groups, 8)
    )
    read = max(
        degree([q * pitch + g for g in range(start, start + 8)])
        for q in range(4)
        for start in range(0, groups, 8)
    )
    write = max(
        degree([(v % 4) * pitch + v // 4 for v in range(start, start + 8)])
        for start in range(0, k // 4, 8)
    )
    assert (old_read, read, write) == (4, 1, 1)
    return dict(
        k=k,
        vector_pitch=pitch,
        extra_shared_bytes=16 * pitch * 4 - k * 4,
        old_max_words_per_bank_per_128B_group=old_read,
        new_max_words_per_bank_per_128B_group=read,
        new_scatter_max_words_per_bank_per_128B_group=write,
        all_input_words_matched=k,
    )


if __name__ == "__main__":
    dest = Path(__file__).resolve().parent / "layout-check.json"
    dest.write_text(
        json.dumps(
            dict(
                cases=[verify(k) for k in (4608, 6144)],
                scope="Groups of eight lanes request 32 FP32 words in a 128-byte shared-memory transaction. This is an address model, not a measured hardware counter.",
            ),
            indent=2,
        )
        + "\n"
    )
