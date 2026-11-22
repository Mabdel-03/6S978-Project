"""Forward-pass accounting and immutable evaluation manifests."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import uuid


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ForwardLog:
    def __init__(self, root):
        self.root = Path(root)
        self.path = self.root / "forward_pass_log.jsonl"

    @contextmanager
    def run(self, *, phase, population, condition, n_queries, attempt=None, purpose="", candidate="original"):
        lock = self.path.with_suffix(".lock")
        lock.parent.mkdir(exist_ok=True, parents=True)
        with lock.open("x"):
            pass
        try:
            entries = [json.loads(line) for line in self.path.read_text().splitlines()] if self.path.exists() else []
            starts = [e for e in entries if e.get("event") == "start"]
            if attempt is not None:
                if attempt not in (1, 2, 3):
                    raise ValueError("Only attempts 1, 2, 3 are permitted.")
                if population not in ("dev", "guard") and phase != "final":
                    raise ValueError("Edited-model development may access only dev or guard.")
                if phase != "final":
                    group = [e for e in starts if e.get("attempt") == attempt and e.get("phase") != "final"]
                    if population == "guard":
                        if condition != "intact":
                            raise ValueError("Guard exposes only aggregate intact accuracy.")
                        if sum(e["population"] == "guard" for e in group) >= 5:
                            raise ValueError("Attempt's five guard runs exhausted.")
                    elif sum(e["population"] == "dev" for e in group) >= 50:
                        raise ValueError("Attempt's 50 development passes exhausted.")
            if candidate != "original" and phase == "final":
                frozen = json.loads((self.root / "frozen_candidates.json").read_text())
                if candidate not in frozen["candidates"]:
                    raise ValueError("Candidate was not frozen before final evaluation.")
                if any(e["phase"] == "final" and e["candidate"] == candidate and
                       e["condition"] == condition for e in starts):
                    raise ValueError("Candidate already consumed this final-condition run.")
            identifier = uuid.uuid4().hex
            start = {"event": "start", "id": identifier, "utc": datetime.now(timezone.utc).isoformat(),
                     "phase": phase, "population": population, "condition": condition,
                     "n_queries": n_queries, "attempt": attempt, "purpose": purpose,
                     "candidate": candidate}
            with self.path.open("a") as stream:
                stream.write(json.dumps(start) + "\n")
        finally:
            lock.unlink()
        t0 = time.monotonic()
        status = "failed"
        try:
            yield identifier
            status = "completed"
        finally:
            with self.path.open("a") as stream:
                stream.write(json.dumps({"event": status, "id": identifier,
                                         "elapsed_seconds": time.monotonic() - t0}) + "\n")
