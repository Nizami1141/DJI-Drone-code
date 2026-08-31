"""
Приём сырого H.264 (Annex B) потока с телефона и декодирование в кадры BGR.

Телефон подключается как TCP-клиент, ПК слушает порт. Так проще для КПП:
у ПК фиксированный адрес, телефоны могут переподключаться сколько угодно.
"""

import socket
import threading
import time
from typing import Callable, Optional

import av
import numpy as np

# Логи PyAV о повреждённых кадрах в начале потока — норма, глушим шум.
av.logging.set_level(av.logging.FATAL)


class FrameReceiver:
    """
    Слушает TCP-порт, принимает поток от телефона, отдаёт декодированные
    кадры через колбэк on_frame(numpy BGR).

    Работает в отдельном потоке; колбэк вызывается ИЗ ЭТОГО ПОТОКА,
    поэтому в GUI данные надо передавать через Qt-сигнал, а не напрямую.
    """

    READ_SIZE = 65536

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9000,
        on_frame: Optional[Callable[[np.ndarray], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
    ):
        self.host = host
        self.port = port
        self.on_frame = on_frame
        self.on_status = on_status

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._server: Optional[socket.socket] = None

        self.frames_decoded = 0
        self.bytes_received = 0
        self.last_frame_time = 0.0

    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    @property
    def is_running(self) -> bool:
        return self._running

    # ------------------------------------------------------------------

    def _status(self, message: str) -> None:
        if self.on_status:
            self.on_status(message)

    def _run(self) -> None:
        try:
            self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._server.bind((self.host, self.port))
            self._server.listen(1)
            self._server.settimeout(1.0)
        except OSError as exc:
            self._status(f"Не удалось занять порт {self.port}: {exc}")
            self._running = False
            return

        self._status(f"Ожидание телефона на порту {self.port}...")

        while self._running:
            try:
                conn, addr = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            self._status(f"Телефон подключён: {addr[0]}")
            try:
                self._handle_connection(conn)
            except Exception as exc:  # noqa: BLE001 — соединение не должно ронять приём
                self._status(f"Разрыв соединения: {exc}")
            finally:
                try:
                    conn.close()
                except OSError:
                    pass
                if self._running:
                    self._status("Телефон отключился, жду переподключения...")

        self._status("Приём остановлен")

    def _handle_connection(self, conn: socket.socket) -> None:
        conn.settimeout(5.0)

        # Отдельный декодер на каждое соединение: после переподключения
        # поток начинается заново и старое состояние декодера мешает.
        codec = av.CodecContext.create("h264", "r")

        while self._running:
            try:
                data = conn.recv(self.READ_SIZE)
            except socket.timeout:
                continue

            if not data:
                break  # телефон закрыл соединение

            self.bytes_received += len(data)

            try:
                packets = codec.parse(data)
            except Exception:  # noqa: BLE001 — битый участок потока, ждём следующий
                continue

            for packet in packets:
                try:
                    frames = codec.decode(packet)
                except Exception:  # noqa: BLE001 — до первого ключевого кадра это норма
                    continue

                for frame in frames:
                    image = frame.to_ndarray(format="bgr24")
                    self.frames_decoded += 1
                    self.last_frame_time = time.time()
                    if self.on_frame:
                        self.on_frame(image)