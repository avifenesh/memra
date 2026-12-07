#!/bin/bash
set -euo pipefail
work=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(dirname "$work")
bench=$(dirname "$(dirname "$root")")
cd "$work"
exec 9>scatter.lock
flock -n 9 || exit 0
test -s "$root/SHA256SUMS"
if [[ -s SHA256SUMS ]]; then
    sha256sum --check --status SHA256SUMS
    exit 0
fi
library="$root/scatter/target/release/libinkling_retained_pack_scatter.so"
for cohort in synchronous staggered; do
    /usr/bin/python3 bench_scatter.py "$bench" "$root/routes.json" "$library" "$cohort" \
        8GiB_second_visit_lru "$cohort.json" > "$cohort.log" 2>&1
done
sha256sum synchronous.json staggered.json bench_packs.py bench_scatter.py arena.py run_scatter.sh > SHA256SUMS.pending
mv SHA256SUMS.pending SHA256SUMS
