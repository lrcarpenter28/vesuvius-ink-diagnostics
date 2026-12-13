#!/usr/bin/env bash
set -euo pipefail
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "=== DISK ==="
df -h /content
echo "=== PYTHON & AUTH ==="
python3 -c "
import json, os, urllib.request
has_hf = bool(os.environ.get('HF_TOKEN'))
req = urllib.request.Request('https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt', method='HEAD')
with urllib.request.urlopen(req, timeout=15) as resp:
    s3_status = resp.status
print(json.dumps({'python_ok': True, 'hf_token_injected': has_hf, 's3_open_data_http': s3_status}))
assert has_hf and s3_status == 200
"
echo "SMOKE_OK"
