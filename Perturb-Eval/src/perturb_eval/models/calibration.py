"""Train-only probability calibration for profile models (spec §11.2 "frozen_calibrated"; plan B5, T-M10).

A profile model (CellGemma, adapted C2S) outputs a predicted change Δ̂ per gene, not class probabilities. Closed-class
queries get probabilities from a small multinomial logistic map over MODEL-DERIVED features only, fit on training
conditions and frozen (hash in the system config) before any dev/test answer is produced:

    direction3   features [v/ε, |v|/ε, listed]  -> {up, down, equivalent_mean}   (ε = the query's stated margin)
    binary_de    features [|v|, listed]          -> {de, not_de}                   (legacy P01)
    binary_direction features [v, listed]        -> {up, down}                     (legacy P02)

``v`` is the model's value on the query's scale (Δ̂, or Δ̂_B − Δ̂_A, or Δ̂_AB − Δ̂_A − Δ̂_B); ``listed`` = 1 if the
gene appeared in the model's own output list. Scaling by the margin lets one direction3 map serve every margin and
contrast scale. Fitted, self-reported and candidate-likelihood probabilities are never mixed (T-M10): the engine
records which source produced each answer.

The uncalibrated fallback (pilot only, marked ``uncalibrated``) is a fixed monotone map with no fitted parameters.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

CLASSES = {"direction3": ["up", "down", "equivalent_mean"], "binary_de": ["de", "not_de"],
           "binary_direction": ["up", "down"]}
FEATURES = {"direction3": ["v_over_eps", "abs_v_over_eps", "listed"], "binary_de": ["abs_v", "listed"],
            "binary_direction": ["v", "listed"]}


def features(kind: str, v: np.ndarray, listed: np.ndarray, eps: float | None = None) -> np.ndarray:
    v = np.asarray(v, np.float64)
    li = np.asarray(listed, np.float64)
    if kind == "direction3":
        if not eps or eps <= 0:
            raise ValueError("direction3 features need the query margin")
        return np.stack([v / eps, np.abs(v) / eps, li], 1)
    if kind == "binary_de":
        return np.stack([np.abs(v), li], 1)
    if kind == "binary_direction":
        return np.stack([v, li], 1)
    raise ValueError(kind)


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_multinomial(X: np.ndarray, y: np.ndarray, n_classes: int, l2: float = 1e-2, iters: int = 500,
                    tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Full-batch L-BFGS-free Newton-ish fit (gradient descent with backtracking) on standardized features.
    Returns (W, b, mu, sd) with probabilities softmax(((X-mu)/sd) @ W.T + b)."""
    X = np.asarray(X, np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    n, d = Z.shape
    Y = np.zeros((n, n_classes))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((n_classes, d))
    b = np.log(np.clip(Y.mean(0), 1e-6, None))

    def loss(W, b):
        P = _softmax(Z @ W.T + b)
        return -np.mean(np.log(np.clip((P * Y).sum(1), 1e-300, None))) + 0.5 * l2 * (W ** 2).sum(), P

    f, P = loss(W, b)
    step = 1.0
    for _ in range(iters):
        G = (P - Y)
        gW = G.T @ Z / n + l2 * W
        gb = G.mean(0)
        while True:
            W2, b2 = W - step * gW, b - step * gb
            f2, P2 = loss(W2, b2)
            if f2 <= f - 1e-4 * step * ((gW ** 2).sum() + (gb ** 2).sum()) or step < 1e-8:
                break
            step *= 0.5
        if f - f2 < tol:
            W, b, f, P = W2, b2, f2, P2
            break
        W, b, f, P = W2, b2, f2, P2
        step = min(step * 2.0, 8.0)
    return W, b, mu, sd


@dataclass
class Calibrator:
    maps: dict[str, dict[str, Any]]  # kind -> {classes, W, b, mu, sd, n_train, ...}

    def proba(self, kind: str, X: np.ndarray) -> np.ndarray:
        m = self.maps[kind]
        Z = (np.asarray(X, np.float64) - np.array(m["mu"])) / np.array(m["sd"])
        return _softmax(Z @ np.array(m["W"]).T + np.array(m["b"]))

    def to_json(self) -> str:
        return json.dumps({"schema": "pe-calibrator-1", "maps": self.maps}, sort_keys=True, indent=1)

    def sha256(self) -> str:
        return hashlib.sha256(self.to_json().encode()).hexdigest()

    @classmethod
    def from_json(cls, text: str) -> "Calibrator":
        d = json.loads(text)
        if d.get("schema") != "pe-calibrator-1":
            raise ValueError("not a pe-calibrator-1 file")
        return cls(d["maps"])


def uncalibrated_proba(kind: str, X: np.ndarray) -> np.ndarray:
    """Fixed monotone map with no fitted parameters (pilot only; results marked `uncalibrated`)."""
    X = np.asarray(X, np.float64)
    if kind == "direction3":
        r = X[:, 0]  # v / eps
        z = np.stack([2.0 * (r - 1.0), 2.0 * (-r - 1.0), np.zeros_like(r)], 1)
        return _softmax(z)
    if kind == "binary_de":
        p = X[:, 0] / (1.0 + X[:, 0])
        return np.stack([p, 1 - p], 1)
    if kind == "binary_direction":
        p = 1.0 / (1.0 + np.exp(-X[:, 0]))
        return np.stack([p, 1 - p], 1)
    raise ValueError(kind)
