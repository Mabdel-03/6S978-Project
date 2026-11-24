"""Convenience verifier for the variant-panel task (runs in the sandbox AFTER the agent finished).

Uses the copy of dnaharness/runtime/scoring.py shipped next to this file (tests/scoring.py). Authoritative
per-variant scores are recomputed on the host (analysis.collect / analysis.vep_panel).
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import score_panel  # noqa: E402

gold = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold.json")))
ans_path = "/logs/agent/answer.txt"
answer = open(ans_path).read().strip() if os.path.exists(ans_path) else None
res = score_panel(answer, gold["pathogenic"], gold["ids"])
os.makedirs("/logs/verifier", exist_ok=True)
json.dump({"correct": int(res["exact"]), "valid_output": int(bool(answer)), "mapped": int(res["valid"]),
           "f1": res["f1"]}, open("/logs/verifier/reward.json", "w"))
json.dump({"answer": answer, **res}, open("/logs/verifier/prediction.json", "w"))
print(json.dumps({"valid": bool(answer), **res}))
