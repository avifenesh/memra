#!/usr/bin/env bash
# Teeth for tools/package-release-guard.sh: proves bad tag, version mismatch, missing claim
# fail closed and valid package tags pass for all three hardware packages.
set -euo pipefail

here=$(cd -- "$(dirname -- "$0")/.." && pwd)
guard="$here/tools/package-release-guard.sh"
tmp=$(mktemp -d "${TMPDIR:-/tmp}/memra-pkg-guard-test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

bare="$tmp/origin.git"
repo="$tmp/work"
git init -q --bare "$bare"
git init -q "$repo"
git -C "$repo" config user.name "Test"
git -C "$repo" config user.email "test@example.com"
git -C "$repo" remote add origin "$bare"

for pkg in memra-5090 memra-6k memra-spark; do
  mkdir -p "$repo/crates/$pkg"
  printf '[package]\nname = "%s"\nversion = "0.141.1"\n' "$pkg" > "$repo/crates/$pkg/Cargo.toml"
done
git -C "$repo" add .
git -C "$repo" commit -qm "init"
git -C "$repo" push -q origin HEAD:refs/heads/main

# 1. Unknown package tag or non-semver suffix refuses
for bad in "memra-unknown-v0.141.1" "memra-5090-v0.141.1-rc1" "memra-5090-v1a.2.3"; do
  if "$guard" "$bad" "$repo" origin >/dev/null 2>&1; then
    echo "FAIL: invalid tag '$bad' was accepted" >&2; exit 1
  fi
done

# 2. Version mismatch refuses
if "$guard" "memra-5090-v0.142.0" "$repo" origin >/dev/null 2>&1; then
  echo "FAIL: version mismatch was accepted" >&2; exit 1
fi

# 3. Unclaimed valid version refuses
if "$guard" "memra-5090-v0.141.1" "$repo" origin >/dev/null 2>&1; then
  echo "FAIL: unclaimed tag was accepted" >&2; exit 1
fi

# 4. Claimed valid versions pass independently for each package
for pkg in memra-5090 memra-6k memra-spark; do
  tag="${pkg}-v0.141.1"
  git -C "$repo" push -q origin "HEAD:refs/heads/release/claim-$tag"
  "$guard" "$tag" "$repo" origin >/dev/null
done

# 5. Bumping ONLY memra-5090 allows releasing memra-5090-v0.142.0 while 6k and spark stay 0.141.1
printf '[package]\nname = "memra-5090"\nversion = "0.142.0"\n' > "$repo/crates/memra-5090/Cargo.toml"
git -C "$repo" commit -qam "bump memra-5090"
git -C "$repo" push -q origin "HEAD:refs/heads/release/claim-memra-5090-v0.142.0"
"$guard" "memra-5090-v0.142.0" "$repo" origin >/dev/null
if "$guard" "memra-spark-v0.142.0" "$repo" origin >/dev/null 2>&1; then
  echo "FAIL: memra-spark passed with stale version" >&2; exit 1
fi

echo "test_package_release_guard: PASS (5/5 cases)"
