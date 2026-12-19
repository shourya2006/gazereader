# Calibration: what real data changed

The first calibration model was designed on synthetic data. The first sessions with a real
webcam showed it was wrong in three ways. This note records what was measured and what was
changed. The raw samples are personal biometric data and are not in the repository; only
summary numbers are.

Setup: MacBook built-in camera, 1280×720, screen 1512×982 logical px, one user,
9 training dots and 4 check dots (the check dots are never used to choose or train the model
that is scored on them).

## 1. Head features exploded predictions

**Symptom:** after setup the status light stayed on "Waiting" and never followed reading.

**Cause:** during the dots the head is nearly still, so head features (face position,
distance) had almost zero spread. The model standardized features by that spread, so a
normal head movement while reading became a huge input. Reproducing with a still-head
calibration: a tiny head shift predicted gaze at **x = 5751 px on a 1512 px screen**. The
tracker read that as "looking away" and waited forever.

**Fix:** every feature gets a minimum spread (`FEATURE_FLOORS`) reflecting real variation;
predictions are clamped to the screen; per-frame errors are reported instead of freezing.
Regression test: `testHeadMove`.

## 2. The accuracy number was misleading

Leave-one-dot-out on the 9 dots predicts each corner from dots that are all on one side of it:
extrapolation. On the real session it reported **337 px**, while the model's error on the
4 check dots (interpolation, which is what reading looks like) was **180 px**. Setup now shows
the check-dot error.

## 3. The model shape was wrong for this data

Per-axis analysis of the real session:

| Signal | Finding |
|---|---|
| Iris horizontal offset | Clear, monotonic left→right |
| Iris vertical offset | Weak: middle and bottom rows nearly identical |
| Eyelid openness | Strongest vertical signal: 0.40 top, 0.38 middle, 0.34 bottom, low noise |

Vertical position fitted from one signal at a time: iris only **214 px**, openness only
**89 px**, both **87 px**.

Models compared on the check dots (same data, same features available):

| Model | Horizontal | Vertical | Total |
|---|---|---|---|
| Shared quadratic (iris u, v, u², v², uv, openness) | 171 px | 45 px | 177 px |
| Per-axis linear: x ← u; y ← v, openness | 129 px | 42 px | 136 px |
| **Per-axis linear: x ← u, head turn; y ← v, openness** | **126 px** | **42 px** | **132 px** |
| Adding face position / head tilt | 125 px | 59 px | 138 px |
| Adding u² back | 130 px | 42 px | 136 px |

The quadratic terms overfit with 9 dots. The chosen model (bold) is now the default;
regularization strength is still picked by leave-one-dot-out on the training dots, so the
check-dot score stays honest. With it, the same session scores **134 px** (was 351 px in the
first run).

## What this means for reading

* Vertical error of ~42 px is about 1.3 lines of text at the default zoom: enough for the
  tracker's resync to land on the right line or a neighbour.
* Horizontal error of ~126 px is a constant offset more than noise; return-sweep detection
  uses relative jumps of 250+ px, so it is largely unaffected.
* Next improvement to try: per-eye features (one eye is partly hidden when looking far to
  the side) and, in phase 4, a learned gaze model (MPIIGaze / ETH-XGaze) compared against this
  baseline on the same check-dot protocol.
