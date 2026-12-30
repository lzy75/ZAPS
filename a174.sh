#!/usr/bin/env bash
# Short release path for the four-line terminal bootstrap.
set -euo pipefail
[[ $1 =~ ^[0-9a-f]{40}$ ]] || exit 64
git cat-file blob "$1:projects/run_a174.sh" | bash -s -- "$1"
