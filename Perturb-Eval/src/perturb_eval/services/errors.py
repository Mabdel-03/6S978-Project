"""Typed failures raised by the trusted host-side agent (spec §17.4).

Harbor 0.27 classifies trial exceptions by ``type(e).__name__`` (harbor/models/trial/error_policy.py).
Unknown names default to should_grade=True / has_valid_reward=True, i.e. an infrastructure failure
would be scored as a valid zero. Every job YAML therefore overrides the policy for each name in
``INFRA_EXCEPTION_NAMES`` (see ``perturb_eval.harbor.jobs``). The class names are part of the
contract: renaming one silently drops it out of the override table, which test_g1_jobs checks.
"""

from __future__ import annotations


class PerturbEvalAgentError(RuntimeError):
    """Base class. Never caught and converted into a model failure."""

    error_code = "internal"


class PredictionServiceUnavailable(PerturbEvalAgentError):
    """Connection refused/reset, DNS, timeout: the service never produced a typed response."""

    error_code = "service_unavailable"


class PredictionServiceProtocolError(PerturbEvalAgentError):
    """The service answered but violated pe-service-1 (bad JSON, wrong request_id, wrong schema)."""

    error_code = "protocol_error"


class IncompatibleModelManifest(PerturbEvalAgentError):
    """Served manifest hash differs from the one declared for the run (a hard stop at run level)."""

    error_code = "manifest_mismatch"


class AgentSetupFailure(PerturbEvalAgentError):
    """Sandbox preparation failed (mkdir, upload, malformed task instruction)."""

    error_code = "agent_setup"


class PerturbEvalInfraError(PerturbEvalAgentError):
    """Any other non-model failure (engine crash, ledger miss in replay, unsafe profile handle)."""

    error_code = "infrastructure"


# Exception type names whose trials must be neither graded nor counted as valid rewards.
# Includes Harbor/stdlib names that can escape from the environment layer.
INFRA_EXCEPTION_NAMES: tuple[str, ...] = (
    "PredictionServiceUnavailable",
    "PredictionServiceProtocolError",
    "IncompatibleModelManifest",
    "AgentSetupFailure",
    "PerturbEvalInfraError",
    "PerturbEvalAgentError",
    "AgentTimeoutError",
    "RuntimeError",
    "FileNotFoundError",
    "MemoryLimitExceededError",
    "NonZeroAgentExitCodeError",
    "OSError",
    "TimeoutError",
    "ValueError",
)
