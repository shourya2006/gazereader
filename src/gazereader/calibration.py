# Per-user calibration: 9 dots to train, 4 check dots to measure honestly.
# Separate linear ridge models per screen axis (see docs/calibration-analysis.md):
#   x <- iris u, head turn      y <- iris v, eyelid openness
import json

import numpy as np

from .features import NUM_FEATURES

MODEL_VERSION = 5

# Minimum spread per feature. The head barely moves during the dots, so without a
# floor any head movement while reading looks enormous and blows up the prediction.
FEATURE_FLOORS = np.array([0.01, 0.01, 0.02, 0.02, 0.02, 0.02, 0.005, 0.01])

X_FEATURES = (0, 2)   # eyeU, noseX
Y_FEATURES = (1, 7)   # eyeV, openness
ALPHAS = (0.3, 1.0, 3.0, 10.0, 30.0)


def mat(z, cols):
    return np.column_stack([np.ones(len(z))] + [z[:, c] for c in cols])


def ridge(X, y, alpha):
    penalty = alpha * np.eye(X.shape[1])
    penalty[0, 0] = 0.0   # don't shrink the bias
    return np.linalg.solve(X.T @ X + penalty, X.T @ y)


def scale(X):
    return X.mean(axis = 0), np.maximum(X.std(axis = 0), FEATURE_FLOORS)


class GazeCalibration:
    def __init__(self, mean, std, wx, wy, sw, sh, alpha = 1.0,
                 looErr = float('nan'), valErr = float('nan'),
                 xf = X_FEATURES, yf = Y_FEATURES):
        self.mean = mean
        self.std = std
        self.wx = wx
        self.wy = wy
        self.sw = sw
        self.sh = sh
        self.alpha = alpha
        self.looErr = looErr   # leave-one-dot-out on the 9 dots (pessimistic)
        self.valErr = valErr   # on the 4 check dots (honest)
        self.xf = tuple(xf)
        self.yf = tuple(yf)

    @property
    def err(self):
        return self.valErr if np.isfinite(self.valErr) else self.looErr

    def predict(self, vector):
        z = (np.atleast_2d(vector) - self.mean) / self.std
        x = mat(z, self.xf) @ self.wx
        y = mat(z, self.yf) @ self.wy
        return float(x[0]), float(y[0])

    def save(self, path):
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(json.dumps({
            'version': MODEL_VERSION, 'alpha': self.alpha,
            'xf': list(self.xf), 'yf': list(self.yf),
            'mean': self.mean.tolist(), 'std': self.std.tolist(),
            'wx': self.wx.tolist(), 'wy': self.wy.tolist(),
            'sw': self.sw, 'sh': self.sh,
            'looErr': self.looErr, 'valErr': self.valErr,
        }, indent = 2))

    @staticmethod
    def load(path):
        # None if missing, broken or from an older version -> forces a fresh setup
        try:
            d = json.loads(path.read_text())
            if d.get('version') != MODEL_VERSION or len(d['mean']) != NUM_FEATURES:
                return None
            return GazeCalibration(np.array(d['mean']), np.array(d['std']),
                                   np.array(d['wx']), np.array(d['wy']),
                                   d['sw'], d['sh'], d['alpha'],
                                   d.get('looErr', float('nan')), d.get('valErr', float('nan')),
                                   d['xf'], d['yf'])
        except (OSError, KeyError, ValueError, TypeError):
            return None


class CalibrationSession:
    def __init__(self, sw, sh):
        self.sw = sw
        self.sh = sh
        self.samples = {}
        self.targets = {}
        self.validation = set()

    def add(self, tid, xy, vector, validation = False):
        self.targets[tid] = xy
        if validation:
            self.validation.add(tid)
        self.samples.setdefault(tid, []).append(np.asarray(vector, dtype = float))

    def tIds(self):
        return [t for t, v in self.samples.items() if v and t not in self.validation]

    def vIds(self):
        return [t for t, v in self.samples.items() if v and t in self.validation]

    def arr(self, ids):
        X, Y = [], []
        for tid in ids:
            V = np.array(self.samples[tid])
            # drop the 20% furthest from the median (stray glances, half blinks)
            if len(V) >= 5:
                med = np.median(V, axis = 0)
                dist = np.linalg.norm((V - med) / np.maximum(V.std(axis = 0), 1e-9), axis = 1)
                V = V[dist <= np.quantile(dist, 0.8)]
            X.append(V)
            Y.append(np.tile(self.targets[tid], (len(V), 1)))
        return np.vstack(X), np.vstack(Y)

    def fitOn(self, ids, alpha):
        X, Y = self.arr(ids)
        mean, std = scale(X)
        Z = (X - mean) / std
        wx = ridge(mat(Z, X_FEATURES), Y[:, 0], alpha)
        wy = ridge(mat(Z, Y_FEATURES), Y[:, 1], alpha)
        return mean, std, wx, wy

    def dotErr(self, model, tid):
        mean, std, wx, wy = model
        Z = (np.array(self.samples[tid]) - mean) / std
        px = np.median(mat(Z, X_FEATURES) @ wx)
        py = np.median(mat(Z, Y_FEATURES) @ wy)
        tx, ty = self.targets[tid]
        return float(np.hypot(px - tx, py - ty))

    def loo(self, alpha = 1.0):
        ids = self.tIds()
        errs = []
        for t in ids:
            model = self.fitOn([i for i in ids if i != t], alpha)
            errs.append(self.dotErr(model, t))
        return float(np.mean(errs))

    def fit(self):
        train = self.tIds()
        if len(train) < 5:
            raise ValueError('need samples for at least 5 targets')

        alpha = min(ALPHAS, key = self.loo)
        loo = self.loo(alpha)

        val = float('nan')
        checks = self.vIds()
        if checks:
            model = self.fitOn(train, alpha)
            val = float(np.mean([self.dotErr(model, t) for t in checks]))

        # final model uses every dot, check dots included
        mean, std, wx, wy = self.fitOn(train + checks, alpha)
        return GazeCalibration(mean, std, wx, wy, self.sw, self.sh, alpha, loo, val)

    def saveRaw(self, path):
        # raw numbers only (no images), for offline analysis
        path.parent.mkdir(parents = True, exist_ok = True)
        path.write_text(json.dumps({
            'screen': [self.sw, self.sh],
            'targets': {str(k): v for k, v in self.targets.items()},
            'validation': sorted(self.validation),
            'samples': {str(k): [s.tolist() for s in v] for k, v in self.samples.items()},
        }))


def ninePts(w, h, margin = 0.08):
    xs = [margin * w, w / 2, (1 - margin) * w]
    ys = [margin * h, h / 2, (1 - margin) * h]
    pts = [(x, y) for y in ys for x in xs]
    centre = pts.pop(4)
    return [centre] + pts


def checkPts(w, h):
    return [(0.3 * w, 0.3 * h), (0.7 * w, 0.3 * h), (0.7 * w, 0.7 * h), (0.3 * w, 0.7 * h)]
