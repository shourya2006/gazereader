# Replay video of a recorded session: the page, where your eyes were, the highlighted line,
# scrolls and status. Rebuilt from the recorded numbers only (camera video is never saved).
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pymupdf

BG = (243, 239, 236)       # BGR
PAGE = (255, 255, 255)
BAR = (205, 200, 196)
AMBER = (65, 165, 242)
TEAL = (142, 159, 14)
NAVY = (68, 42, 31)
STATUS = {'Following': (142, 159, 14), 'Waiting': (31, 121, 183), 'Paused': (128, 114, 107),
          "Can't see you": (48, 48, 197), 'Not set up · press C': (48, 48, 197)}


def render(path, out, speed = 1.0, maxW = 1280):
    recs = [json.loads(l) for l in open(path)]
    samples = [r for r in recs if r['type'] == 'sample']
    if not samples:
        raise ValueError('no samples in this recording')

    lays = [r for r in recs if r['type'] == 'layout']
    vw = max((r.get('vw') or 0) for r in lays) or int(max(l[4] for r in lays for l in r['lines']) + 60)
    vh = int(max(r['vh'] for r in lays))
    k = min(1.0, maxW / vw)
    W, H = int(vw * k) // 2 * 2, int(vh * k) // 2 * 2

    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    vid = cv2.VideoWriter(str(out), fourcc, 30, (W, H))
    if not vid.isOpened():
        vid = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), 30, (W, H))

    doc = None
    pix = {}
    lay = None
    flash, flashT = '', -1e9
    t0 = samples[0]['t']
    step = max(1, int(round(speed)))
    cnt = 0

    def pageImg(i, w, h):
        # real PDF page, rendered once at the recorded zoom
        key = (i, w, h)
        if key not in pix:
            m = pymupdf.Matrix(w / doc[i].rect.width, h / doc[i].rect.height)
            pm = doc[i].get_pixmap(matrix = m, alpha = False)
            img = np.frombuffer(pm.samples, np.uint8).reshape(pm.height, pm.width, 3)
            pix[key] = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return pix[key]

    i = 0
    for r in recs:
        if r['type'] == 'doc':
            try:
                doc = pymupdf.open(r['path'])
                pix.clear()
            except Exception:
                doc = None
            continue
        if r['type'] == 'layout':
            lay = r
            continue

        i += 1
        if r['actions']:
            flash, flashT = {'scrollBy': 'auto scroll', 'nextPg': 'next page', 'turnNext': 'next page (corner)', 'turnPrev': 'previous page (corner)'}.get(r['actions'][0], r['actions'][0]), r['t']
        if i % step or lay is None:
            continue

        sy = r['scroll']
        frame = np.full((int(vh), int(vw), 3), BG, np.uint8)
        pages = lay.get('pages')

        if pages:
            for pg in range(len(pages)):
                x, y, w, h = [int(v) for v in pages[pg]]
                top, bot = y - int(sy), y - int(sy) + h
                if bot < 0 or top > vh:
                    continue
                if doc is not None and pg < doc.page_count:
                    img = pageImg(pg, w, h)
                    a, b = max(0, -top), min(h, int(vh) - top)
                    cx0, cx1 = max(0, x), min(int(vw), x + w)
                    frame[top + a:top + b, cx0:cx1] = img[a:b, cx0 - x:cx1 - x]
                else:
                    cv2.rectangle(frame, (x, max(0, top)), (x + w, min(int(vh), bot)), PAGE, -1)

        if doc is None or not pages:
            for l in lay['lines']:
                y0, y1 = l[3] - sy, l[5] - sy
                if -20 < y0 < vh:
                    mid = int((y0 + y1) / 2)
                    cv2.rectangle(frame, (int(l[2]), mid - 3), (int(l[4]), mid + 3), BAR, -1)

        lid = r.get('line')
        if lid is not None and lid < len(lay['lines']) and r['status'] != 'Paused':
            l = lay['lines'][lid]
            over = frame.copy()
            cv2.rectangle(over, (int(l[2]) - 6, int(l[3] - sy) - 3), (int(l[4]) + 6, int(l[5] - sy) + 3), AMBER, -1)
            frame = cv2.addWeighted(over, 0.35, frame, 0.65, 0)

        if r.get('layout'):
            gx, gy = int(r['layout'][0]), int(r['layout'][1] - sy)
            cv2.circle(frame, (gx, gy), 11, (255, 255, 255), -1)
            cv2.circle(frame, (gx, gy), 9, TEAL, -1)

        st = r['status']
        cv2.rectangle(frame, (int(vw) - 230, 10), (int(vw) - 10, 46), (255, 255, 255), -1)
        cv2.circle(frame, (int(vw) - 210, 28), 7, STATUS.get(st, NAVY), -1)
        cv2.putText(frame, st, (int(vw) - 195, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, STATUS.get(st, NAVY), 2, cv2.LINE_AA)
        cv2.putText(frame, f"{r['t'] - t0:6.1f}s  {r['mode']}", (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, NAVY, 2, cv2.LINE_AA)
        if r['t'] - flashT < 0.8:
            cv2.putText(frame, flash, (14, int(vh) - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, AMBER, 2, cv2.LINE_AA)

        vid.write(cv2.resize(frame, (W, H), interpolation = cv2.INTER_AREA))
        cnt += 1

    vid.release()
    return {'frames': cnt, 'seconds': round(cnt / 30 * step, 1), 'size': [W, H], 'realPdf': doc is not None, 'out': str(out)}


def main():
    from .paths import SESSIONS_DIR

    ap = argparse.ArgumentParser(description = 'Make a replay video from a GazeReader session (latest one if none given).')
    ap.add_argument('session', nargs = '?', help = 'session file or name, e.g. session-20261220-050641')
    ap.add_argument('-o', '--out', type = Path)
    ap.add_argument('--speed', type = float, default = 1.0, help = '2 = twice as fast')
    args = ap.parse_args()

    lst = sorted(SESSIONS_DIR.glob('session-*.jsonl'))
    if args.session is None:
        if not lst:
            sys.exit('No recordings yet. Run: uv run gazereader --sample --record')
        path = lst[-1]
    else:
        path = Path(args.session)
        if not path.exists():
            path = SESSIONS_DIR / (args.session if args.session.endswith('.jsonl') else args.session + '.jsonl')
        if not path.exists():
            sys.exit('No such session. Recorded sessions:\n  ' + '\n  '.join(p.stem for p in lst))

    out = args.out or Path('replays') / (path.stem + '.mp4')
    out.parent.mkdir(parents = True, exist_ok = True)
    print(f'Rendering {path.stem} ...')
    res = render(path, out, args.speed)
    print(f"Saved {res['out']}  ({res['seconds']} s, {'real PDF pages' if res['realPdf'] else 'text shown as bars'})")
