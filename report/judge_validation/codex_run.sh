#!/usr/bin/env bash
# Run the Codex third rater on the blinded batches.  usage: codex_run.sh <batchdir> [batch files...]
# Read-only sandbox, shell/browser/apps/plugins disabled, ephemeral session, empty working directory.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); D=$1; shift
W=$D/cwd; mkdir -p "$W" "$D/out"
files=("$@"); [ ${#files[@]} -eq 0 ] && files=("$D"/batch_*.txt)
for f in "${files[@]}"; do
  b=$(basename "$f" .txt)
  [ -s "$D/out/$b.jsonl" ] && { echo "skip $b"; continue; }
  /orcd/pool/005/hmor/6S978/envs/main/bin/python - "$HERE/codex_prompt.md" "$f" > "$D/out/$b.prompt" <<'PY'
import sys, re
t = open(sys.argv[1]).read()
t = re.search(r"<!-- BEGIN TEMPLATE -->\n(.*)<!-- END TEMPLATE -->", t, re.S).group(1)
sys.stdout.write(t.replace("{ITEMS}", open(sys.argv[2]).read()))
PY
  /home/hmor/.local/bin/codex exec --skip-git-repo-check --ephemeral --ignore-rules -s read-only -C "$W" \
      --disable shell_tool --disable apps --disable plugins --disable browser_use --disable in_app_browser \
      --disable computer_use --json -o "$D/out/$b.jsonl" - < "$D/out/$b.prompt" > "$D/out/$b.events" 2> "$D/out/$b.err"
  echo "done $b: $(wc -l < "$D/out/$b.jsonl") lines"
done
