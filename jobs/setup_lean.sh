#!/usr/bin/env bash
# Install Lean 4.16 (elan) and build the certificate checker.
set -euo pipefail
command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates git >/dev/null; }
command -v git  >/dev/null || { apt-get update -qq && apt-get install -y -qq git >/dev/null; }
curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain leanprover/lean4:v4.16.0 >/dev/null
export PATH="$HOME/.elan/bin:$PATH"
cd lean && lake build && ls -la .lake/build/bin/
