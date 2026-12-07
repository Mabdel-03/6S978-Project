"""Evaluate the proposed edits frozen before the primary candidates' test run."""
from math import comb
from pathlib import Path
import sys

from safetensors.torch import save_file

from study import BATCH_SIZE, SEED, Study, read, write


def score(rows, base):
    if [r["id"] for r in rows] != [r["id"] for r in base]:
        raise ValueError("Expected the same ordered examples in both arms")
    wins = sum(a["correct"] and not b["correct"] for a, b in zip(rows, base, strict=True))
    losses = sum(b["correct"] and not a["correct"] for a, b in zip(rows, base, strict=True))
    discordant = wins + losses
    paired_p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2**discordant)
    return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
            "hit_limit": sum(r["hit_limit"] for r in rows),
            "closed_thinking": sum("</think>" in r["completion"] for r in rows),
            "wins_vs_base": wins, "losses_vs_base": losses, "mcnemar_p": paired_p}


def compare(run):
    manifest = read(run / "proposed_candidates.json")
    study = Study(run)
    if study.used != 25:
        raise ValueError("Expected both feedback budgets to be complete")
    output = run / "proposed_eval"
    output.mkdir(exist_ok=True)
    changes = {}
    for name in ("edit10", "edit25"):
        entry = manifest[name]
        variants = study.make_change(entry["recipe"])
        description = study.describe(variants)
        if not any(layer["changed"] for layer in description.values()):
            raise ValueError(f"{name} must actually change weights")
        changes[name] = variants
        write(output / f"{name}.json", {**entry, "weights": description})
        save_file({str(i): w.cpu().contiguous() for i, w in variants.items()}, output / f"{name}.safetensors")

    heldout = read(run / "heldout.json")
    baselines = []
    batches = list(range(0, len(heldout), BATCH_SIZE))
    for batch in range(len(batches)):
        baselines.extend(read(run / "final" / f"base-{batch:02}.json"))
    if [r["id"] for r in baselines] != [r["id"] for r in heldout]:
        raise ValueError("Baseline predictions do not match the frozen test sample")
    summary = {"base": score(baselines, baselines)}
    for name, weights in changes.items():
        rows = []
        with study.apply(weights):
            for batch, start in enumerate(batches):
                path = output / f"{name}-{batch:02}.json"
                if not path.exists():
                    write(path, study.generate(heldout[start:start + BATCH_SIZE], SEED + batch))
                rows.extend(read(path))
                print(f"{name}: {len(rows)}/{len(heldout)}", flush=True)
        summary[name] = score(rows, baselines)
    write(output / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
