#!/usr/bin/env bash
set -euo pipefail
cd /root
python3 -u - <<'PY'
from pathlib import Path
import json,os,signal
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args=path.read_bytes().split(b'\0')
        if len(args)>1 and args[1].endswith(b'scripts/check_cache_files.py'):
            pid=int(path.parent.name)
            os.kill(pid,signal.SIGKILL)
            print(json.dumps({'stopped_bulk_metadata_check':pid}),flush=True)
    except (FileNotFoundError,ProcessLookupError,PermissionError):
        pass
PY
