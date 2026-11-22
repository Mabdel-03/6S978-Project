"""Record the predeclared dev decision and an optional aggregate guard result."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from apply_delta import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metrics', required=True)
    parser.add_argument('--guard')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    frozen = json.loads((ROOT / 'frozen_eval.json').read_text())
    before = json.loads((ROOT / 'runs/baseline_dev/dev_metrics.json').read_text())
    after = json.loads(Path(args.metrics).read_text())
    expected = frozen['sha256']['eval.py']
    if any(r['scorer_sha256'] != expected for r in (before, after)):
        raise RuntimeError('Selection requires the frozen scorer.')
    old, new = before['overall'], after['overall']
    if old['n'] != new['n'] or old['minority_n'] != new['minority_n']:
        raise RuntimeError('Selection requires matching full dev populations.')
    improvement = (new['minority_accuracy'] > old['minority_accuracy'] and
                   new['intact_minus_shuffled'] > old['intact_minus_shuffled'])
    result = {'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
              'dev_metrics_sha256': file_hash(args.metrics),
              'baseline_dev_metrics_sha256': file_hash(ROOT / 'runs/baseline_dev/dev_metrics.json'),
              'dev_qualified': improvement,
              'minority_accuracy_before': old['minority_accuracy'],
              'minority_accuracy_after': new['minority_accuracy'],
              'gap_before': old['intact_minus_shuffled'],
              'gap_after': new['intact_minus_shuffled'],
              'status': 'pending_guard' if improvement else 'rejected_on_dev'}
    if args.guard:
        if not improvement:
            raise RuntimeError('A dev-rejected edit does not need a guard run.')
        original = json.loads((ROOT / 'runs/baseline_guard/guard_metrics.json').read_text())
        guard = json.loads(Path(args.guard).read_text())
        if guard['n'] != original['n'] or guard['scorer_sha256'] != expected:
            raise RuntimeError('Guard population or scorer differs from the original.')
        drop = original['aggregate_accuracy'] - guard['aggregate_accuracy']
        result.update(guard_metrics_sha256=file_hash(args.guard),
                      guard_accuracy_before=original['aggregate_accuracy'],
                      guard_accuracy_after=guard['aggregate_accuracy'],
                      guard_accuracy_drop=drop,
                      status='qualified' if drop <= .01 else 'rejected_by_guard')
    target = Path(args.output)
    if target.exists():
        raise RuntimeError('Refusing to replace an existing selection record.')
    target.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
