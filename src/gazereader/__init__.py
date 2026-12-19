# GazeReader: read PDFs hands-free with your eyes.
import argparse
import os
import sys
from pathlib import Path

__version__ = '0.1.0'


def main():
    ap = argparse.ArgumentParser(prog = 'gazereader', description = 'Read PDFs hands-free with your eyes.')
    ap.add_argument('pdf', nargs = '?', type = Path, help = 'PDF file to open')
    ap.add_argument('--mouse', action = 'store_true', help = 'demo mode: the mouse pointer stands in for your eyes')
    ap.add_argument('--camera', type = int, default = 0, help = 'camera index (default 0)')
    ap.add_argument('--calibrate', action = 'store_true', help = 'run setup again even if saved')
    ap.add_argument('--record', action = 'store_true', help = 'save gaze traces (numbers only) for replay/tuning')
    ap.add_argument('--sample', action = 'store_true', help = 'open a built-in sample document')
    args = ap.parse_args()

    for var, val in (('GLOG_minloglevel', '2'), ('TF_CPP_MIN_LOG_LEVEL', '2'), ('OPENCV_LOG_LEVEL', 'ERROR')):
        os.environ.setdefault(var, val)

    from PySide6.QtWidgets import QApplication

    from .paths import APP_DIR, getModel
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setOrganizationName('GazeReader')
    app.setApplicationName('GazeReader')

    worker = None
    if not args.mouse:
        from .camera import CameraWorker, askCam
        model = getModel()
        if not askCam(args.camera):
            print('Camera not available yet: if macOS asked for permission, allow it; '
                  'GazeReader keeps trying for 30 seconds.', file = sys.stderr)
        worker = CameraWorker(model, args.camera)

    win = MainWindow('mouse' if args.mouse else 'camera', worker, args.record, args.calibrate)
    win.show()

    pdf = args.pdf
    if args.sample:
        from .sample import mkSample
        pdf = mkSample(APP_DIR / 'sample.pdf')
    if pdf is not None:
        win.openPdf(pdf)
    else:
        win.openDlg()
    sys.exit(app.exec())
