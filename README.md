# GazeReader

Read PDFs hands-free on a Mac. GazeReader watches **where you are reading** through the
built-in webcam and scrolls or turns the page for you when you reach the end, so your hands
stay free.

> Status: Phase 1 (first version). The reading logic is tested with simulated gaze and in the
> real window; tuning with a live camera is the next step.

## Try it

Requires macOS, [uv](https://docs.astral.sh/uv/) and a webcam.

```bash
uv sync
uv run gazereader --sample          # camera mode, opens a sample document
uv run gazereader path/to/file.pdf  # your own PDF
uv run gazereader --sample --mouse  # demo mode: the mouse pointer stands in for your eyes
```

On first run in camera mode:

1. macOS asks for camera access for the app you launched from (e.g. Terminal). Allow it.
2. The face model (~3.6 MB, Google MediaPipe) downloads once.
3. Setup: check your position, then follow 9 dots and 4 accuracy-check dots with your eyes
   (about 30 seconds). Space or click to continue.

### Keys

| Key | Action |
|---|---|
| Space | Pause / resume following |
| U | Undo the last automatic scroll or page turn |
| ← / → (PgUp / PgDn) | Previous / next page |
| C | Calibrate again |
| H | Toggle the line highlight |
| D | Debug view: gaze dot and detected text lines |
| ⌘O | Open a PDF |

Other options: `--calibrate` (redo setup), `--camera N` (pick a camera),
`--record` (save gaze traces for tuning; numbers only, never video).

## How it works

```
camera ─▶ face landmarks ─▶ eye features ─▶ calibration ─▶ smoothing ─▶ reading tracker ─▶ controller ─▶ viewer
          (MediaPipe)        (iris in eye)   (ridge reg.)   (One-Euro)   (line + sweeps)     (when to move)
```

Webcam gaze is only accurate to a few lines of text, so GazeReader doesn't scroll to "where
the dot is". Instead:

* **Line snapping.** The viewer knows where every text line is (from the PDF), so gaze is
  matched to lines, not pixels.
* **Return sweeps.** At the end of a line your eyes jump far left to start the next one. Each
  sweep advances the tracked line by exactly one, however noisy the vertical estimate is.
* **Resync.** If the gaze sits clearly on another line for a while (re-reading, skipping), the
  tracker moves there. Quick glances are ignored.
* **Controller rules.** Act only while you are clearly reading; when in doubt, wait; after any
  interruption (looking away, face lost), wait until reading resumes.

| Module | Role |
|---|---|
| `features.py` | Landmarks → iris position within the eye, head pose proxies, blink detection |
| `calibration.py` | Per-axis ridge regression from 9 dots, scored on 4 held-out check dots ([analysis](docs/calibration-analysis.md)) |
| `filters.py` | One-Euro filter for jitter-free gaze |
| `pdf_layout.py` | Text line boxes from the PDF, mapped into the viewer layout |
| `tracker.py` | Which line is being read (sweeps + resync) |
| `controller.py` | Status light and scroll / page-turn decisions |
| `camera.py` | Camera + MediaPipe on a background thread |
| `ui/` | PDF viewer, setup screen, main window |
| `recorder.py` | Optional gaze-trace recording and offline replay (`gazereader-replay`) |

## Privacy

Everything runs on your Mac. Camera frames are analysed and discarded immediately; no video or
images are saved or sent anywhere. Calibration is stored in
`~/Library/Application Support/GazeReader/`. Recordings (opt-in, `--record`) contain only
numbers: timestamps, feature values and gaze coordinates.

## Tests

```bash
uv run pytest
```

* Unit tests for features, calibration, filter, PDF layout, tracker and controller.
* Simulated readers with realistic noise: across 20 random readers with about one line of
  vertical noise, the tracker is on the exact line ~92% of the time and never more than one
  line off.
* End-to-end tests that drive the real window (offscreen) with simulated reading, including
  crossing a page boundary and page-turn mode.

## Roadmap

1. **First version** (this): setup, Smooth Scroll, Page Turn, look-away pause, status light, undo.
2. **Smarter reading:** skim/re-read detection, adapting to reading speed, glance-up undo.
3. **Hands-free control:** eye shortcuts (long blink, hold a corner), settings, two-column papers.
4. **ML and proof:** reading-state classifier trained on recordings, gaze CNN
   (MPIIGaze / ETH-XGaze) vs. the current features, ablations, user study with 8-12 people.

## Known limitations

* Calibration is tuned on real sessions (check-dot error ~130 px on a MacBook camera); the
  reading tracker's thresholds still come from simulation.
* Two-column PDFs: moving from the bottom of one column to the top of the next relies on resync
  (about 1 second) rather than a sweep.
* Scanned PDFs without selectable text can't be followed.
* Dim light, strong backlight and glasses with glare reduce accuracy.

## Licences

MediaPipe (Apache-2.0), PySide6 (LGPL-3.0), OpenCV (Apache-2.0), PyMuPDF (AGPL-3.0; fine for an
open-source project, swap for `pypdfium2` if closed-source distribution is ever needed).
