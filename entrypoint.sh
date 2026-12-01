#!/usr/bin/env bash
set -euo pipefail
test -n "${JUPYTER_TOKEN:-}" || { echo 'JUPYTER_TOKEN must be supplied by the launch environment.' >&2; exit 1; }
python3 /dli/task/tools/runtime_identity.py
python3 /dli/task/tools/assets.py verify --root /dli/task/.cache/assets
exec python3 /dli/task/tools/runtime_profile.py start -- jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
  --ServerApp.root_dir=/workspace/learner --ServerApp.port_retries=0 \
  --ServerApp.allow_remote_access=True --ServerApp.trust_xheaders=True \
  --ServerApp.log_level=WARN
