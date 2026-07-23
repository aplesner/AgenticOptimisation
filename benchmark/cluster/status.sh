#!/usr/bin/env bash
# Show Slurm state and a concise result inventory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "$HERE/config.sh"
job=${1:-$(cat "$HERE/.last-job" 2>/dev/null || true)}

if [[ -n "$job" ]]; then
    echo "== squeue: $job =="
    ssh "$CLUSTER_SSH" "squeue -j '$job' -o '%.18i %.9P %.22j %.2t %.10M %.10l %.4C %.10m %R' || true"
    echo "== sacct: $job =="
    ssh "$CLUSTER_SSH" "sacct -j '$job' -X -o JobID,State,Elapsed,NodeList,ReqCPUS,MaxRSS,ExitCode --units=G 2>/dev/null || true"
fi

echo "== remote results =="
ssh "$CLUSTER_SSH" "python3 - <<'PY'
import glob, json, os
files = sorted(glob.glob('$REMOTE_RESULTS/*.json'))
print(f'{len(files)} result(s)')
for path in files:
    try:
        d = json.load(open(path))
        c = d.get('cluster') or {}
        print(f\"{os.path.basename(path):42} task={d.get('task','rvs'):7} correct={str(d.get('correct')):5} score={str(d.get('score_geomean_speedup')):8} node={c.get('host','?')} elapsed={c.get('elapsed_seconds','?')}s\")
    except Exception as e:
        print(path, e)
PY"
