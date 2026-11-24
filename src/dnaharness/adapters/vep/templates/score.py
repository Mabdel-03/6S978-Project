"""Convenience verifier for the variant-effect task (runs in the sandbox AFTER the agent finished).

Uses the copy of dnaharness/runtime/scoring.py shipped next to this file (tests/scoring.py), so it does
not depend on the runtime baked into bio-sandbox.sif. Authoritative scores are recomputed on the host.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scoring import score_binary  # noqa: E402

gold = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold.json")))
ans_path = "/logs/agent/answer.txt"
answer = open(ans_path).read().strip() if os.path.exists(ans_path) else None
valid = bool(answer)
res = score_binary(answer, gold["answer"]) if valid else {
    "predicted_label": None, "correct": False, "mapped": False, "segment": ""}
os.makedirs("/logs/verifier", exist_ok=True)
json.dump({"correct": int(res["correct"]), "valid_output": int(valid), "mapped": int(res["mapped"])},
          open("/logs/verifier/reward.json", "w"))
json.dump({"answer": answer, **res}, open("/logs/verifier/prediction.json", "w"))
print(json.dumps({"valid": valid, **res}))
