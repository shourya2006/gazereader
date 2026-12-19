"""Per-user calibration: map eye features to a point on the screen.

During setup the user looks at 9 dots. For each dot we collect ~1 second of
feature vectors. We then fit a ridge regression from features to screen
coordinates. Eye position gets quadratic terms (the eye is a ball, so the
relation isn't perfectly linear); head features stay linear.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def design_matrix(z: np.ndarray) -> np.ndarray:
    """z: standardized features (n, 7) -> model inputs with bias and eye quadratics."""
    u, v = z[:, 0], z[:, 1]
    head = z[:, 2:]
    return np.column_stack([np.ones(len(z)), u, v, u * u, v * v, u * v, head])


def _ridge(X: np.ndarray, Y: np.ndarray, alpha: float) -> np.ndarray:
    penalty = alpha * np.eye(X.shape[1])
    penalty[0, 0] = 0.0  # don't shrink the bias
    return np.linalg.solve(X.T @ X + penalty, X.T @ Y)


@dataclass
class GazeCalibration:
    mean: np.ndarray
    std: np.ndarray
    weights: np.ndarray            # (n_terms, 2)
    screen_w: float
    screen_h: float
    loo_error_px: float = float("nan")   # leave-one-dot-out error, in screen pixels
    alpha: float = 1.0

    def predict(self, vector: np.ndarray) -> tuple[float, float]:
        z = ((np.atleast_2d(vector) - self.mean) / self.std)
        x, y = (design_matrix(z) @ self.weights)[0]
        return float(x), float(y)

    # ----- persistence -----
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "mean": self.mean.tolist(), "std": self.std.tolist(),
            "weights": self.weights.tolist(),
            "screen_w": self.screen_w, "screen_h": self.screen_h,
            "loo_error_px": self.loo_error_px, "alpha": self.alpha,
        }, indent=2))

    @classmethod
    def load(cls, path: Path) -> "GazeCalibration | None":
        try:
            d = json.loads(path.read_text())
            return cls(np.array(d["mean"]), np.array(d["std"]), np.array(d["weights"]),
                       d["screen_w"], d["screen_h"], d.get("loo_error_px", float("nan")),
                       d.get("alpha", 1.0))
        except (OSError, KeyError, ValueError):
            return None


@dataclass
class CalibrationSession:
    """Collects samples while the user looks at each target dot."""

    screen_w: float
    screen_h: float
    samples: dict[int, list[np.ndarray]] = field(default_factory=dict)
    targets: dict[int, tuple[float, float]] = field(default_factory=dict)

    def add(self, target_id: int, target_xy: tuple[float, float], vector: np.ndarray) -> None:
        self.targets[target_id] = target_xy
        self.samples.setdefault(target_id, []).append(np.asarray(vector, dtype=float))

    def _arrays(self, exclude: int | None = None):
        X, Y = [], []
        for tid, vecs in self.samples.items():
            if tid == exclude or not vecs:
                continue
            V = np.array(vecs)
            # Drop the samples furthest from the median (stray glances, half blinks).
            med = np.median(V, axis=0)
            dist = np.linalg.norm((V - med) / (V.std(axis=0) + 1e-9), axis=1)
            keep = dist <= np.quantile(dist, 0.8) if len(V) >= 5 else np.ones(len(V), bool)
            X.append(V[keep])
            Y.append(np.tile(self.targets[tid], (int(keep.sum()), 1)))
        return np.vstack(X), np.vstack(Y)

    def fit(self, alpha: float = 1.0) -> GazeCalibration:
        if len([v for v in self.samples.values() if v]) < 5:
            raise ValueError("need samples for at least 5 targets")
        X, Y = self._arrays()
        mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
        W = _ridge(design_matrix((X - mean) / std), Y, alpha)
        cal = GazeCalibration(mean, std, W, self.screen_w, self.screen_h, alpha=alpha)
        cal.loo_error_px = self.leave_one_out_error(alpha)
        return cal

    def leave_one_out_error(self, alpha: float = 1.0) -> float:
        """Honest accuracy estimate: predict each dot from a model fitted without it."""
        errs = []
        for tid, vecs in self.samples.items():
            if not vecs:
                continue
            X, Y = self._arrays(exclude=tid)
            mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
            W = _ridge(design_matrix((X - mean) / std), Y, alpha)
            pred = design_matrix((np.array(vecs) - mean) / std) @ W
            errs.append(np.linalg.norm(np.median(pred, axis=0) - np.array(self.targets[tid])))
        return float(np.mean(errs))


def nine_point_targets(w: float, h: float, margin: float = 0.08) -> list[tuple[float, float]]:
    """Target dots (in the calibration window's coordinates), centre first."""
    xs = [margin * w, w / 2, (1 - margin) * w]
    ys = [margin * h, h / 2, (1 - margin) * h]
    pts = [(x, y) for y in ys for x in xs]
    centre = pts.pop(4)
    return [centre] + pts
