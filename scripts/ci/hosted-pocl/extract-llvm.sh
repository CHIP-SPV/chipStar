#!/usr/bin/env bash
# The pinned docker save has a single COPY layer for the complete x86 SDK.
# Extract only that layer. No Docker daemon, cross sysroot or image registry.
set -euo pipefail
image=$1
[[ -f "$image" && ! -L "$image" ]]
echo "8514e969ae25fe47f4a176ffbb4f1bb1ba3b56e32473a8e03ec0a0e23bc7ce5d  $image" | sha256sum --check -
layer=54d4fcc0a857291ce52a8dbd3eb1f4e748f3162960cb33a40eb3435702e272f5
zstd -dc "$image" | tar -xOf - "blobs/sha256/$layer" |
    tar -xf - -C "$2" --strip-components=2 opt/llvm-x86-aarch64
