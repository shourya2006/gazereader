"""GazeReader: read PDFs hands-free with your eyes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

__version__ = "0.1.0"


def main() -> None:
    ap = argparse.ArgumentParser(prog="gazereader", description="Read PDFs hands-free with your eyes.")
    ap.add_argument("pdf", nargs="?", type=Path, help="PDF file to open")
    ap.add_argument("--mouse", action="store_true", help="demo mode: the mouse pointer stands in for your eyes")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--calibrate", action="store_true", help="run setup again even if saved")
    ap.add_argument("--record", action="store_true", help="save gaze traces (numbers only) for replay/tuning")
    ap.add_argument("--sample", action="store_true", help="open a built-in sample document")
    args = ap.parse_args()

    from PySide6.QtWidgets import QApplication

    from .paths import APP_DIR, ensure_model
    from .ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setOrganizationName("GazeReader")
    app.setApplicationName("GazeReader")

    worker = None
    if not args.mouse:
        from .camera import CameraWorker
        worker = CameraWorker(ensure_model(), args.camera)

    win = MainWindow(source="mouse" if args.mouse else "camera", camera_worker=worker,
                     record=args.record, force_calibration=args.calibrate)
    win.show()

    pdf = args.pdf
    if args.sample:
        from .sample import make_sample_pdf
        pdf = make_sample_pdf(APP_DIR / "sample.pdf")
    if pdf is not None:
        win.open_pdf(pdf)
    else:
        win.open_dialog()
    sys.exit(app.exec())
