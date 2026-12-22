# Optional session recording (numbers only, never video) and offline replay.
# Lets the tracker and controller be re-run on real gaze data without a camera.
import argparse
import json
import time
from pathlib import Path

from .controller import Controller, Frame, Mode
from .pdf_layout import LayoutLine
from .tracker import ReadingTracker


class Recorder:
    def __init__(self, folder):
        folder.mkdir(parents = True, exist_ok = True)
        self.path = folder / time.strftime('session-%Y%m%d-%H%M%S.jsonl')
        self.f = self.path.open('w')

    def doc(self, path):
        self.write({'type': 'doc', 'path': str(path)})

    def layout(self, lines, vh, vw = None, zoom = None, pages = None):
        # pages = [x, y, w, h] of each page in the layout, so a replay can draw the real PDF
        self.write({'type': 'layout', 'vh': vh, 'vw': vw, 'zoom': zoom, 'pages': pages,
                    'lines': [[l.id, l.page, l.x0, l.y0, l.x1, l.y1, l.last] for l in lines]})

    def sample(self, **fields):
        self.write({'type': 'sample', **fields})

    def write(self, rec):
        if self.f.closed:
            return
        self.f.write(json.dumps(rec, separators = (',', ':')) + '\n')

    def close(self):
        self.f.close()


def replay(path, verbose = False):
    tracker = ReadingTracker()
    ctrl = Controller()
    lines = []
    vh = 800.0
    cnt = {'samples': 0, 'sweep': 0, 'resync': 0, 'init': 0, 'scrollBy': 0, 'nextPg': 0}

    for raw in path.open():
        rec = json.loads(raw)
        if rec['type'] == 'doc':
            continue
        if rec['type'] == 'layout':
            lines = [LayoutLine(*l) for l in rec['lines']]
            vh = rec['vh']
            tracker.setLines(lines)
            continue

        cnt['samples'] += 1
        t = rec['t']
        gaze = tuple(rec['layout']) if rec.get('layout') else None
        out = tracker.update(t, gaze)
        if out.event:
            cnt[out.event] += 1

        ln = lines[out.lineId] if out.lineId is not None else None
        nxt = lines[ln.id + 1] if ln is not None and ln.id + 1 < len(lines) else None
        frame = Frame(t, rec['face'], out,
                      ln.cy - rec['scroll'] if ln else None,
                      ln.page if ln else None,
                      bool(ln and ln.last),
                      rec.get('shown', 0), vh, Mode(rec.get('mode', 'scroll')),
                      nxt.cy - rec['scroll'] if nxt else None)
        status, actions = ctrl.update(frame)
        for a in actions:
            cnt[a.kind] += 1
            if a.kind == 'scrollBy':
                tracker.suppress(t + 0.35)   # same settle time as the app

        if verbose and (out.event or actions):
            print(f'{t:9.2f}s line={out.lineId} event={out.event} status={status.value} actions={actions}')
    return cnt


def main():
    ap = argparse.ArgumentParser(description = 'Replay a GazeReader session recording.')
    ap.add_argument('recording', type = Path)
    ap.add_argument('-v', '--verbose', action = 'store_true')
    args = ap.parse_args()
    print(replay(args.recording, args.verbose))
