"""
Окно оператора: видео, счётчики объектов, панель управления полётом.

Управление устроено намеренно "тупо": кнопки шлют команды, дрон исполняет.
Никакой автоматики "лети к обнаруженной машине" здесь пока нет — сначала
надо убедиться, что ручные команды доходят и отрабатываются предсказуемо.
"""

import time
from collections import deque
from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QLabel,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from commander import CommandServer
from detector import RU_LABELS, Detector, DetectionResult, draw_detections
from receiver import FrameReceiver


class CounterTile(QFrame):
    def __init__(self, title: str):
        super().__init__()
        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumWidth(120)

        layout = QVBoxLayout(self)
        layout.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("color: #555; font-size: 12px;")

        self.value_label = QLabel("0")
        self.value_label.setStyleSheet("font-size: 28px; font-weight: 600;")

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

    def set_value(self, value: int) -> None:
        self.value_label.setText(str(value))


class MainWindow(QMainWindow):

    frame_ready = pyqtSignal(np.ndarray)
    status_changed = pyqtSignal(str)
    control_status = pyqtSignal(str)
    telemetry_received = pyqtSignal(dict)

    def __init__(
        self,
        port: int = 9000,
        detector: Optional[Detector] = None,
        detect_every: int = 3,
        enable_control: bool = True,
    ):
        super().__init__()
        self.setWindowTitle("КПП — мониторинг с дрона")
        self.resize(1280, 820)

        self.detector = detector
        self.detect_every = max(1, detect_every)

        self._frame_index = 0
        self._last_result: Optional[DetectionResult] = None
        self._frame_times: deque = deque(maxlen=30)
        self._last_position = None

        self._build_ui(enable_control)

        self.receiver = FrameReceiver(
            port=port,
            on_frame=self.frame_ready.emit,
            on_status=self.status_changed.emit,
        )
        self.frame_ready.connect(self._on_frame)
        self.status_changed.connect(self._on_status)
        self.receiver.start()

        self.commander: Optional[CommandServer] = None
        if enable_control:
            self.commander = CommandServer(
                port=port + 1,
                on_telemetry=self.telemetry_received.emit,
                on_status=self.control_status.emit,
            )
            self.control_status.connect(self._on_control_status)
            self.telemetry_received.connect(self._on_telemetry)
            self.commander.start()

        self._ui_timer = QTimer(self)
        self._ui_timer.timeout.connect(self._refresh_stats)
        self._ui_timer.start(500)

    # ------------------------------------------------------------------

    def _build_ui(self, enable_control: bool) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # --- левая часть: видео и счётчики ---
        left = QVBoxLayout()

        self.video_label = QLabel("Ожидание видеопотока с телефона...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(760, 500)
        self.video_label.setStyleSheet(
            "background: #1c1c1c; color: #999; font-size: 15px;"
        )
        left.addWidget(self.video_label, stretch=1)

        counters_row = QGridLayout()
        self.tiles = {}
        for column, (key, title) in enumerate(RU_LABELS.items()):
            tile = CounterTile(title)
            self.tiles[key] = tile
            counters_row.addWidget(tile, 0, column)
        left.addLayout(counters_row)

        status_row = QHBoxLayout()
        self.status_label = QLabel("Запуск...")
        self.status_label.setStyleSheet("font-size: 13px;")
        self.stats_label = QLabel("")
        self.stats_label.setStyleSheet("color: #666; font-size: 12px;")
        self.detect_button = QPushButton("Пауза детекции")
        self.detect_button.setCheckable(True)
        self.detect_button.clicked.connect(self._toggle_detection)

        status_row.addWidget(self.status_label, stretch=1)
        status_row.addWidget(self.stats_label)
        status_row.addWidget(self.detect_button)
        left.addLayout(status_row)

        root.addLayout(left, stretch=3)

        # --- правая часть: управление ---
        if enable_control:
            root.addWidget(self._build_control_panel(), stretch=1)

    def _build_control_panel(self) -> QWidget:
        panel = QWidget()
        panel.setMaximumWidth(300)
        layout = QVBoxLayout(panel)

        # Телеметрия
        telemetry_box = QGroupBox("Состояние дрона")
        telemetry_layout = QVBoxLayout(telemetry_box)
        self.altitude_label = QLabel("Высота: —")
        self.altitude_label.setStyleSheet("font-size: 20px; font-weight: 600;")
        self.flying_label = QLabel("В воздухе: —")
        self.gps_label = QLabel("GPS: —")
        self.gps_label.setWordWrap(True)
        self.mode_label = QLabel("Режим: —")
        self.link_label = QLabel("Канал команд: ожидание")
        self.link_label.setWordWrap(True)
        telemetry_layout.addWidget(self.altitude_label)
        telemetry_layout.addWidget(self.flying_label)
        telemetry_layout.addWidget(self.gps_label)
        telemetry_layout.addWidget(self.mode_label)
        telemetry_layout.addWidget(self.link_label)
        layout.addWidget(telemetry_box)

        # Высота
        altitude_box = QGroupBox("Высота")
        altitude_layout = QVBoxLayout(altitude_box)
        self.altitude_input = QDoubleSpinBox()
        self.altitude_input.setRange(2.0, 100.0)
        self.altitude_input.setValue(20.0)
        self.altitude_input.setSuffix(" м")
        self.altitude_input.setSingleStep(5.0)
        set_altitude_btn = QPushButton("Задать высоту")
        set_altitude_btn.clicked.connect(self._on_set_altitude)
        altitude_layout.addWidget(self.altitude_input)
        altitude_layout.addWidget(set_altitude_btn)
        layout.addWidget(altitude_box)

        # Движение
        move_box = QGroupBox("Движение (удерживается до Стоп)")
        move_grid = QGridLayout(move_box)

        self.speed_input = QDoubleSpinBox()
        self.speed_input.setRange(0.5, 5.0)
        self.speed_input.setValue(2.0)
        self.speed_input.setSuffix(" м/с")
        move_grid.addWidget(QLabel("Скорость"), 0, 0)
        move_grid.addWidget(self.speed_input, 0, 1, 1, 2)

        forward = QPushButton("Вперёд")
        forward.clicked.connect(lambda: self._on_move(pitch=1))
        back = QPushButton("Назад")
        back.clicked.connect(lambda: self._on_move(pitch=-1))
        left_btn = QPushButton("Влево")
        left_btn.clicked.connect(lambda: self._on_move(roll=-1))
        right_btn = QPushButton("Вправо")
        right_btn.clicked.connect(lambda: self._on_move(roll=1))
        yaw_left = QPushButton("Поворот ←")
        yaw_left.clicked.connect(lambda: self._on_yaw(-30))
        yaw_right = QPushButton("Поворот →")
        yaw_right.clicked.connect(lambda: self._on_yaw(30))

        move_grid.addWidget(forward, 1, 1)
        move_grid.addWidget(left_btn, 2, 0)
        move_grid.addWidget(right_btn, 2, 2)
        move_grid.addWidget(back, 3, 1)
        move_grid.addWidget(yaw_left, 4, 0)
        move_grid.addWidget(yaw_right, 4, 2)
        layout.addWidget(move_box)

        # Полёт к координате
        goto_box = QGroupBox("Полёт к координате (нужен GPS)")
        goto_layout = QGridLayout(goto_box)
        self.lat_input = QLineEdit("40.409300")
        self.lng_input = QLineEdit("49.867100")
        self.goto_alt_input = QDoubleSpinBox()
        self.goto_alt_input.setRange(2.0, 100.0)
        self.goto_alt_input.setValue(20.0)
        self.goto_alt_input.setSuffix(" м")
        goto_btn = QPushButton("Лететь и зависнуть")
        goto_btn.clicked.connect(self._on_goto)
        stop_mission_btn = QPushButton("Отменить миссию")
        stop_mission_btn.clicked.connect(self._on_stop_mission)
        copy_btn = QPushButton("Взять текущие координаты")
        copy_btn.clicked.connect(self._on_copy_current)

        goto_layout.addWidget(QLabel("Широта"), 0, 0)
        goto_layout.addWidget(self.lat_input, 0, 1)
        goto_layout.addWidget(QLabel("Долгота"), 1, 0)
        goto_layout.addWidget(self.lng_input, 1, 1)
        goto_layout.addWidget(QLabel("Высота"), 2, 0)
        goto_layout.addWidget(self.goto_alt_input, 2, 1)
        goto_layout.addWidget(copy_btn, 3, 0, 1, 2)
        goto_layout.addWidget(goto_btn, 4, 0, 1, 2)
        goto_layout.addWidget(stop_mission_btn, 5, 0, 1, 2)
        layout.addWidget(goto_box)

        # Симулятор
        sim_box = QGroupBox("Симулятор DJI — снимите винты!")
        sim_layout = QVBoxLayout(sim_box)
        sim_start = QPushButton("Запустить симулятор")
        sim_start.clicked.connect(self._on_sim_start)
        sim_stop = QPushButton("Остановить симулятор")
        sim_stop.clicked.connect(self._on_sim_stop)
        sim_layout.addWidget(sim_start)
        sim_layout.addWidget(sim_stop)
        layout.addWidget(sim_box)

        # Полёт
        flight_box = QGroupBox("Полёт")
        flight_layout = QVBoxLayout(flight_box)

        stop_btn = QPushButton("СТОП (зависнуть)")
        stop_btn.setStyleSheet("font-weight: 600; padding: 10px;")
        stop_btn.clicked.connect(self._on_stop)

        takeoff_btn = QPushButton("Взлёт")
        takeoff_btn.clicked.connect(self._on_takeoff)
        land_btn = QPushButton("Посадка")
        land_btn.clicked.connect(self._on_land)
        rth_btn = QPushButton("Возврат домой (RTH)")
        rth_btn.clicked.connect(self._on_rth)
        release_btn = QPushButton("Отдать управление пульту")
        release_btn.clicked.connect(self._on_release)

        flight_layout.addWidget(stop_btn)
        flight_layout.addWidget(takeoff_btn)
        flight_layout.addWidget(land_btn)
        flight_layout.addWidget(rth_btn)
        flight_layout.addWidget(release_btn)
        layout.addWidget(flight_box)

        layout.addStretch()
        return panel

    # ------------------------------------------------------------------
    # Команды
    # ------------------------------------------------------------------

    def _on_set_altitude(self) -> None:
        if self.commander:
            self.commander.set_altitude(self.altitude_input.value())

    def _on_move(self, pitch: float = 0.0, roll: float = 0.0) -> None:
        if self.commander:
            speed = self.speed_input.value()
            self.commander.move(pitch=pitch * speed, roll=roll * speed)

    def _on_yaw(self, rate: float) -> None:
        if self.commander:
            self.commander.move(yaw=rate)

    def _on_stop(self) -> None:
        if self.commander:
            self.commander.stop_motion()

    def _on_takeoff(self) -> None:
        if self.commander:
            self.commander.takeoff()

    def _on_land(self) -> None:
        if self.commander:
            self.commander.land()

    def _on_rth(self) -> None:
        if self.commander:
            self.commander.return_to_home()

    def _on_goto(self) -> None:
        if not self.commander:
            return
        try:
            lat = float(self.lat_input.text().replace(",", "."))
            lng = float(self.lng_input.text().replace(",", "."))
        except ValueError:
            self.link_label.setText("Некорректные координаты")
            return
        self.commander.goto(lat, lng, self.goto_alt_input.value())

    def _on_stop_mission(self) -> None:
        if self.commander:
            self.commander.stop_mission()

    def _on_copy_current(self) -> None:
        if self._last_position:
            lat, lng = self._last_position
            self.lat_input.setText(f"{lat:.6f}")
            self.lng_input.setText(f"{lng:.6f}")

    def _on_sim_start(self) -> None:
        if self.commander:
            self.commander.simulator_start()

    def _on_sim_stop(self) -> None:
        if self.commander:
            self.commander.simulator_stop()

    def _on_release(self) -> None:
        if self.commander:
            self.commander.release_control()

    # ------------------------------------------------------------------
    # Колбэки
    # ------------------------------------------------------------------

    def _toggle_detection(self, checked: bool) -> None:
        self.detect_button.setText(
            "Возобновить детекцию" if checked else "Пауза детекции"
        )

    def _on_status(self, message: str) -> None:
        self.status_label.setText(message)

    def _on_control_status(self, message: str) -> None:
        self.link_label.setText(message)

    def _on_telemetry(self, message: dict) -> None:
        if message.get("type") != "telemetry":
            return
        altitude = message.get("altitude")
        if altitude is not None:
            self.altitude_label.setText(f"Высота: {altitude:.1f} м")
        flying = message.get("flying")
        vs = message.get("virtual_stick")
        sim = message.get("simulator")
        self.flying_label.setText(
            f"В воздухе: {'да' if flying else 'нет'}   "
            f"Virtual Stick: {'вкл' if vs else 'выкл'}"
            + ("   СИМУЛЯТОР" if sim else "")
        )

        lat = message.get("latitude")
        lng = message.get("longitude")
        sats = message.get("satellites", 0)
        if lat is not None and lng is not None:
            self._last_position = (lat, lng)
            self.gps_label.setText(
                f"GPS: {lat:.6f}, {lng:.6f}   спутников: {sats}"
            )
        mode = message.get("flight_mode")
        if mode:
            self.mode_label.setText(f"Режим: {mode}")

    def _on_frame(self, frame: np.ndarray) -> None:
        self._frame_times.append(time.time())
        self._frame_index += 1

        detection_enabled = (
            self.detector is not None and not self.detect_button.isChecked()
        )

        if detection_enabled and self._frame_index % self.detect_every == 0:
            self._last_result = self.detector.process(frame)
            if self.detector.load_error:
                self.status_label.setText(self.detector.load_error)

        if self._last_result is not None and detection_enabled:
            display = draw_detections(frame, self._last_result)
            for key, tile in self.tiles.items():
                tile.set_value(self._last_result.counts.get(key, 0))
        else:
            display = frame

        self._show_image(display)

    def _show_image(self, image: np.ndarray) -> None:
        height, width, _ = image.shape
        rgb = image[:, :, ::-1].copy()
        qimage = QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimage).scaled(
            self.video_label.width(),
            self.video_label.height(),
            Qt.KeepAspectRatio,
            # FastTransformation вместо Smooth: на каждом кадре сглаживание
            # заметно дороже, а на видео разница почти не видна.
            Qt.FastTransformation,
        )
        self.video_label.setPixmap(pixmap)

    def _refresh_stats(self) -> None:
        fps = 0.0
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 0:
                fps = (len(self._frame_times) - 1) / span

        inference = ""
        if self._last_result is not None and self._last_result.inference_ms:
            inference = f"   инференс: {self._last_result.inference_ms:.0f} мс"

        self.stats_label.setText(
            f"{fps:.1f} FPS   кадров: {self.receiver.frames_decoded}   "
            f"принято: {self.receiver.bytes_received / 1048576:.1f} МБ{inference}"
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        self.receiver.stop()
        if self.commander:
            self.commander.stop()
        super().closeEvent(event)