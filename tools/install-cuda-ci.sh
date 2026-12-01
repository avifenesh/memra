#!/usr/bin/env bash
# Install the CUDA 13.1 compiler packages on GitHub's Ubuntu runners from an authenticated,
# digest-pinned repository bootstrap. Keep every privileged workflow on this one manifest.
set -euo pipefail

. /etc/os-release
arch=$(uname -m)
case "${VERSION_ID:-}:${arch}" in
  22.04:x86_64)
    repo=ubuntu2204
    cuda_arch_dir=x86_64
    keyring_sha=d93190d50b98ad4699ff40f4f7af50f16a76dac3bb8da1eaaf366d47898ff8df
    ;;
  24.04:x86_64)
    repo=ubuntu2404
    cuda_arch_dir=x86_64
    keyring_sha=d2a6b11c096396d868758b86dab1823b25e14d70333f1dfa74da5ddaf6a06dba
    ;;
  22.04:aarch64)
    repo=ubuntu2204
    cuda_arch_dir=sbsa
    keyring_sha=36d1aed84dfcf93ee9a0212d149f1c4187db92e03ab96a759ec0689aa438fd9e
    ;;
  24.04:aarch64)
    repo=ubuntu2404
    cuda_arch_dir=sbsa
    keyring_sha=6ea7d2737648936820e85677177957a0f6521b840d98eb0bbae0a4f003fa7249
    ;;
  *)
    echo "unsupported CI Ubuntu/arch pair: ${VERSION_ID:-missing}:${arch}" >&2
    exit 2
    ;;
esac

scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
package="$scratch/cuda-keyring_1.1-1_all.deb"
curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/$repo/$cuda_arch_dir/cuda-keyring_1.1-1_all.deb" -o "$package"
printf '%s  %s\n' "$keyring_sha" "$package" | sha256sum -c -
sudo dpkg -i "$package"
sudo apt-get update -q
sudo apt-get install -y -q cuda-nvcc-13-1 cuda-cudart-dev-13-1 libcublas-dev-13-1 "$@"
