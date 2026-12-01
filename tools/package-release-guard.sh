#!/usr/bin/env bash
# Per-hardware-package release-tag guard (`memra-5090-vX.Y.Z`, `memra-6k-vX.Y.Z`, `memra-spark-vX.Y.Z`).
#
# Refuses a hardware package tag before any asset builds or publishes if:
#   1. The tag does not match `<pkg>-vX.Y.Z` for a registered hardware package.
#   2. `crates/<pkg>/Cargo.toml`'s `[package].version` does not match `X.Y.Z`.
#   3. The atomic claim branch `refs/heads/release/claim-<tag>` is missing on `remote`.
#
# Usage: tools/package-release-guard.sh <tag> [repo_root] [remote]
set -euo pipefail

tag=${1:?usage: package-release-guard.sh <tag> [repo_root] [remote]}
root=${2:-.}
remote=${3:-origin}

case "$tag" in
  memra-5090-v[0-9]*.[0-9]*.[0-9]*) pkg="memra-5090" ;;
  memra-6k-v[0-9]*.[0-9]*.[0-9]*)   pkg="memra-6k" ;;
  memra-spark-v[0-9]*.[0-9]*.[0-9]*) pkg="memra-spark" ;;
  *)
    echo "::error::package-release-guard: tag '$tag' must be memra-5090-vX.Y.Z, memra-6k-vX.Y.Z or memra-spark-vX.Y.Z"
    exit 1
    ;;
esac

want_ver="${tag#${pkg}-v}"
manifest="$root/crates/$pkg/Cargo.toml"
if [ ! -f "$manifest" ]; then
  echo "::error::package-release-guard: manifest not found at $manifest"
  exit 1
fi

pkg_ver=$(awk -F'"' '
  /^\[package\]/    { s = 1; next }
  /^\[/             { s = 0 }
  s && /^version[ =]/ { print $2; exit }
' "$manifest")

if [ -z "$pkg_ver" ]; then
  echo "::error::package-release-guard: no explicit [package].version found in $manifest"
  exit 1
fi

if [ "$pkg_ver" != "$want_ver" ]; then
  echo "::error::package-release-guard: $pkg version $pkg_ver != tag version $want_ver in $manifest"
  exit 1
fi

claim="refs/heads/release/claim-$tag"
if ! git -C "$root" ls-remote --exit-code "$remote" "$claim" >/dev/null 2>&1; then
  echo "::error::package-release-guard: no claim branch release/claim-$tag on $remote"
  exit 1
fi

echo "package-release-guard: $tag OK ($pkg $pkg_ver matches, claim branch present on $remote)"
