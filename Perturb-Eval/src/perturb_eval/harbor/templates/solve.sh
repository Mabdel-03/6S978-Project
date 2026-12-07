#!/bin/bash
set -euo pipefail
mkdir -p /logs/artifacts
cp /solution/submission.json /logs/artifacts/submission.json
cp /solution/execution.json /logs/artifacts/execution.json
if [ -d /solution/profiles ]; then
  mkdir -p /logs/artifacts/profiles
  cp /solution/profiles/*.npz /logs/artifacts/profiles/
fi
