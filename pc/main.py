"""
Станция оператора КПП.

Проверка связи без детекции и без управления:
    python main.py --no-yolo --no-control

Видео + подсчёт, управление выключено:
    python main.py --no-control

Всё вместе (видео + подсчёт + управление полётом):
    python main.py --model yolo26n.pt
"""

import argparse
import sys

from PyQt5.QtWidgets import QApplication

from detector import Detector
from gui import MainWindow


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Мониторинг КПП с дрона DJI")
    parser.add_argument("--port", type=int, default=9000,
                        help="Порт видео. Команды идут на порт+1")
    parser.add_argument("--model", default="yolo26n.pt",
                        help="Файл весов YOLO")
    parser.add_argument("--conf", type=float, default=0.35,
                        help="Порог уверенности детекции")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Размер входа модели")
    parser.add_argument("--device", default=None,
                        help="cuda, cuda:0 или cpu (по умолчанию — авто)")
    parser.add_argument("--detect-every", type=int, default=3,
                        help="Прогонять детекцию через каждые N кадров")
    parser.add_argument("--no-yolo", action="store_true",
                        help="Только видео, без детекции")
    parser.add_argument("--no-control", action="store_true",
                        help="Без панели управления полётом")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    detector = None
    if not args.no_yolo:
        detector = Detector(
            model_path=args.model,
            confidence=args.conf,
            device=args.device,
            imgsz=args.imgsz,
        )

    app = QApplication(sys.argv)
    window = MainWindow(
        port=args.port,
        detector=detector,
        detect_every=args.detect_every,
        enable_control=not args.no_control,
    )
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())