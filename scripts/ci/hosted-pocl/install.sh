#!/usr/bin/env bash
# Prerequisites for both hosted CPU lanes on a stock ubuntu-24.04 runner.
set -euo pipefail
cd /opt/chipstar-pocl
sudo apt-get update -o Acquire::Retries=3
sudo apt-get install -y --no-install-recommends ./debs/*.deb \
    build-essential cmake ninja-build pkg-config python3-yaml libssl-dev xxd \
    ocl-icd-opencl-dev opencl-headers clinfo libze-dev libhwloc15 libltdl7
