"""
Детекция и подсчёт объектов на кадре через YOLO (ultralytics).

Считаем по COCO-классам, которые есть в предобученной модели:
  person, car, truck, bus, motorcycle.
Отдельного класса "грузовик на КПП" в COCO нет — если по факту точность
на твоих кадрах окажется низкой, модель нужно будет дообучать на своих
данных с объекта, но это отдельный этап.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

# COCO id -> человекочитаемое имя. Остальные классы игнорируем.
TRACKED_CLASSES: Dict[int, str] = {
    0: "person",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

RU_LABELS: Dict[str, str] = {
    "person": "Люди",
    "car": "Легковые",
    "motorcycle": "Мотоциклы",
    "bus": "Автобусы",
    "truck": "Грузовики",
}

# Цвета рамок в BGR
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "person": (60, 200, 60),
    "car": (230, 160, 40),
    "motorcycle": (200, 200, 60),
    "bus": (60, 140, 240),
    "truck": (60, 60, 230),
}


@dataclass
class Detection:
    label: str
    confidence: float
    box: Tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    counts: Dict[str, int] = field(default_factory=dict)
    inference_ms: float = 0.0


class Detector:
    """
    Обёртка над ultralytics YOLO. Модель грузится лениво — при первом кадре,
    чтобы GUI успел открыться и не подвисал на старте.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.35,
        device: Optional[str] = None,
        imgsz: int = 640,
    ):
        self.model_path = model_path
        self.confidence = confidence
        self.device = device
        self.imgsz = imgsz
        self._model = None
        self.load_error: Optional[str] = None

    def _ensure_model(self) -> bool:
        if self._model is not None:
            return True
        if self.load_error is not None:
            return False
        try:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
            if self.device:
                self._model.to(self.device)
            return True
        except Exception as exc:  # noqa: BLE001
            self.load_error = f"Не удалось загрузить модель: {exc}"
            return False

    # ------------------------------------------------------------------

    def process(self, frame: np.ndarray) -> DetectionResult:
        result = DetectionResult()

        if not self._ensure_model():
            return result

        import time

        started = time.perf_counter()
        predictions = self._model.predict(
            frame,
            conf=self.confidence,
            imgsz=self.imgsz,
            verbose=False,
        )
        result.inference_ms = (time.perf_counter() - started) * 1000.0

        counts = {name: 0 for name in TRACKED_CLASSES.values()}

        for prediction in predictions:
            boxes = getattr(prediction, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                if class_id not in TRACKED_CLASSES:
                    continue
                label = TRACKED_CLASSES[class_id]
                confidence = float(box.conf[0])
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])

                result.detections.append(
                    Detection(label=label, confidence=confidence, box=(x1, y1, x2, y2))
                )
                counts[label] += 1

        result.counts = counts
        return result


def draw_detections(frame: np.ndarray, result: DetectionResult) -> np.ndarray:
    """Рисует рамки поверх копии кадра (исходник не трогаем)."""
    import cv2

    canvas = frame.copy()
    for detection in result.detections:
        x1, y1, x2, y2 = detection.box
        color = CLASS_COLORS.get(detection.label, (200, 200, 200))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        caption = f"{detection.label} {detection.confidence:.2f}"
        (text_w, text_h), _ = cv2.getTextSize(
            caption, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        cv2.rectangle(
            canvas, (x1, y1 - text_h - 6), (x1 + text_w + 4, y1), color, -1
        )
        cv2.putText(
            canvas,
            caption,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas