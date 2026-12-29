#!/usr/bin/env bash
# Python 3.12 venv with the pinned dependencies. Needs `uv` (https://docs.astral.sh/uv/).
# Secrets: put  TABPFN_TOKEN=<your key>  into api_keys.local (gitignored) or export it. Nothing is read from here.
set -euo pipefail
cd "$(dirname "$0")"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
echo "setup done. Next:  .venv/bin/python tests.py   (free, no token needed)"
