"""Verifier driver (spec §16.6). Runs inside the separate verifier with ``python3 -I -B``.

Contract:
1. Load trusted gold/episode/receipt FIRST (failure -> verifier error, no reward).
2. Read only the trusted envelope and declared artifacts; strict, hostile-input-safe parsing.
3. Non-terminal status or any hash mismatch -> NO reward is written (reward invalid).
4. Model failures (invalid/length/malformed) -> valid zero with zero coverage.
5. metrics.json + per_query.jsonl, then reward.json atomically (finite scalars only).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from pydantic import ValidationError

from ..hashing import sha256_obj
from ..schemas.enums import Status
from ..schemas.episode import Episode
from ..schemas.execution import ExecutionEnvelope
from ..schemas.gold import Gold
from ..schemas.submission import Submission
from .episode_scorer import SCORER_VERSION, score_episode
from .safeio import UnsafeArtifact, atomic_write_text, load_npz_safe, read_json, resolve_under


class VerifierRefusal(RuntimeError):
    """Trusted-side inconsistency: refuse to emit a reward (Harbor marks reward invalid)."""


def _load_trusted(tests: Path) -> tuple[Episode, Gold, dict]:
    receipt = json.loads((tests / "receipt.json").read_text())
    episode = Episode.model_validate_json((tests / "episode.json").read_text())
    gold = Gold.model_validate_json((tests / "gold.json").read_text())
    if sha256_obj(episode) != receipt["episode_public_sha256"]:
        raise VerifierRefusal("private episode copy does not match receipt hash")
    if gold.episode_id != episode.episode_id or receipt["episode_id"] != episode.episode_id:
        raise VerifierRefusal("gold/receipt/episode IDs disagree")
    return episode, gold, receipt


def grade(tests: Path, artifacts: Path, out: Path) -> dict:
    episode, gold, receipt = _load_trusted(tests)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("reward.json", "reward.txt"):
        (out / stale).unlink(missing_ok=True)

    env_path = artifacts / "execution.json"
    envelope = None
    submission = None
    sub_err = None
    loaded: dict = {}
    if not env_path.exists() and not env_path.is_symlink():
        status: Status | str = "missing_submission"
    else:
        try:
            raw, _, _ = read_json(env_path)
            envelope = ExecutionEnvelope.model_validate(raw)
        except (UnsafeArtifact, ValidationError) as e:
            raise VerifierRefusal(f"trusted execution envelope unreadable: {e}") from e
        if envelope.episode_id != episode.episode_id or envelope.episode_public_sha256 != receipt["episode_public_sha256"]:
            raise VerifierRefusal("envelope does not match this task's episode")
        if envelope.status == "in_progress":
            raise VerifierRefusal("non-terminal execution status; no reward")
        status = envelope.status
        if status in (Status.ok, Status.abstained):
            assert envelope.submission is not None
            try:
                sub_path = resolve_under(artifacts, "submission.json")
                sub_raw, sub_sha, sub_size = read_json(sub_path, episode.output_contract.max_json_bytes)
            except FileNotFoundError as e:
                raise VerifierRefusal("envelope references a submission that was not transferred") from e
            except UnsafeArtifact as e:
                sub_raw, sub_sha, sub_size, sub_err = None, None, None, str(e)
            if sub_sha is not None and (sub_sha != envelope.submission.sha256 or sub_size != envelope.submission.size_bytes):
                raise VerifierRefusal("submission bytes differ from the trusted envelope hash")
            if sub_raw is not None:
                try:
                    submission = Submission.model_validate(sub_raw)
                except ValidationError as e:
                    sub_err = f"schema: {e.error_count()} errors"
            # profile artifacts: hash cross-check + safe load
            if submission is not None:
                declared = {p.path: p for p in submission.profile_artifacts}
                trusted = {p.path: p for p in envelope.profiles}
                if set(declared) != set(trusted):
                    sub_err, submission = "profile artifact set differs from envelope", None
                else:
                    for rel, p in trusted.items():
                        try:
                            genes, values, sha = load_npz_safe(resolve_under(artifacts, rel))
                            loaded[rel] = (genes, values)
                        except FileNotFoundError as e:
                            raise VerifierRefusal(f"profile {rel} not transferred") from e
                        except UnsafeArtifact as e:
                            sub_err, submission = f"profile {rel}: {e}", None
                            break
                        if sha != p.sha256:
                            raise VerifierRefusal(f"profile {rel} hash mismatch")

    profiles = None
    if submission is not None and loaded:
        profiles = {p.kind: (*loaded[p.path], {"effect_scale": p.effect_scale.value,
                                               "reference_frame": p.reference_frame.value})
                    for p in submission.profile_artifacts if p.path in loaded}
    gold_arrays = None
    if (tests / "gold_profile.npz").exists():  # trusted private vector gold (P04)
        import numpy as np

        with np.load(tests / "gold_profile.npz", allow_pickle=False) as z:
            gold_arrays = {k: z[k] for k in z.files}
    result = score_episode(episode, gold, status, submission, sub_err, profiles=profiles, gold_arrays=gold_arrays)
    metrics = result.metrics_json()
    metrics.update({"episode_id": episode.episode_id, "task_family": episode.task_family,
                    "receipt_scorer_version": receipt.get("scorer_version"),
                    "envelope": envelope.model_dump(mode="json") if envelope else None,
                    "submission_error": sub_err})
    atomic_write_text(out / "metrics.json", json.dumps(metrics, sort_keys=True, allow_nan=False))
    atomic_write_text(out / "per_query.jsonl",
                      "".join(json.dumps(r.row(), sort_keys=True, allow_nan=False) + "\n" for r in result.queries))
    reward = result.reward_json()
    atomic_write_text(out / "reward.json", json.dumps(reward, sort_keys=True, allow_nan=False))
    return reward


def main(tests_dir: str = "/tests", artifacts_dir: str = "/logs/artifacts", out_dir: str = "/logs/verifier") -> int:
    try:
        reward = grade(Path(tests_dir), Path(artifacts_dir), Path(out_dir))
    except VerifierRefusal as e:
        print(f"perturb-eval verifier refused to reward: {e}", file=sys.stderr)
        return 3
    print(json.dumps({"scorer_version": SCORER_VERSION, **reward}))
    return 0
