"""
Канал команд ПК -> дрон и телеметрия обратно.

ПК слушает порт (по умолчанию видео_порт + 1), телефон подключается сам.
Формат — одна JSON-строка на сообщение, разделитель '\\n'.

ВАЖНО про сторожевой таймер на телефоне: если команд нет дольше 2 секунд,
дрон обнуляет горизонтальные скорости и зависает. Поэтому при длительном
движении команду move нужно повторять — за это отвечает keepalive-поток.
"""

import json
import socket
import threading
import time
from typing import Callable, Optional


class CommandServer:
    """
    Слушает порт, принимает одно соединение от телефона, шлёт команды
    и принимает телеметрию.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9001,
        on_telemetry: Optional[Callable[[dict], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        heartbeat_interval: float = 0.15,
    ):
        self.host = host
        self.port = port
        self.on_telemetry = on_telemetry
        self.on_status = on_status
        self.heartbeat_interval = heartbeat_interval

        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._server: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._lock = threading.Lock()

        # Последняя команда движения — её повторяет keepalive,
        # чтобы не сработал сторожевой таймер на телефоне.
        self._active_move: Optional[dict] = None

        self.connected = False

    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._heartbeat_thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._heartbeat_thread.start()

    def stop(self) -> None:
        self._running = False
        self._active_move = None
        with self._lock:
            for sock in (self._conn, self._server):
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
            self._conn = None
            self._server = None

    # ------------------------------------------------------------------
    # Отправка команд
    # ------------------------------------------------------------------

    def _send(self, payload: dict) -> bool:
        with self._lock:
            conn = self._conn
        if conn is None:
            self._status("Команда не отправлена: телефон не подключён")
            return False
        try:
            conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
            return True
        except OSError as exc:
            self._status(f"Ошибка отправки команды: {exc}")
            return False

    def takeoff(self) -> bool:
        return self._send({"cmd": "takeoff"})

    def land(self) -> bool:
        self._active_move = None
        return self._send({"cmd": "land"})

    def return_to_home(self) -> bool:
        self._active_move = None
        return self._send({"cmd": "rth"})

    def set_altitude(self, meters: float) -> bool:
        return self._send({"cmd": "altitude", "value": float(meters)})

    def move(self, pitch: float = 0.0, roll: float = 0.0, yaw: float = 0.0) -> bool:
        """
        pitch — вперёд/назад (м/с), roll — вбок (м/с), yaw — поворот (град/с).
        Координаты относительно носа дрона, не сторон света.
        """
        payload = {"cmd": "move", "pitch": float(pitch),
                   "roll": float(roll), "yaw": float(yaw)}
        # Запоминаем, чтобы keepalive повторял её и дрон не остановился
        self._active_move = payload if any((pitch, roll, yaw)) else None
        return self._send(payload)

    def stop_motion(self) -> bool:
        self._active_move = None
        return self._send({"cmd": "stop"})

    def goto(self, lat: float, lng: float, altitude: float = 20.0,
             speed: float = 3.0) -> bool:
        """
        Полёт к GPS-координате с зависанием в конце (waypoint-миссия).
        Требует уверенного GPS — в помещении не сработает.
        """
        self._active_move = None
        return self._send({"cmd": "goto", "lat": float(lat), "lng": float(lng),
                           "alt": float(altitude), "speed": float(speed)})

    def stop_mission(self) -> bool:
        self._active_move = None
        return self._send({"cmd": "stop_mission"})

    def simulator_start(self, lat: float = 40.4093, lng: float = 49.8671) -> bool:
        """Запуск встроенного симулятора DJI. ВИНТЫ ДОЛЖНЫ БЫТЬ СНЯТЫ."""
        return self._send({"cmd": "simulator_start",
                           "lat": float(lat), "lng": float(lng)})

    def simulator_stop(self) -> bool:
        return self._send({"cmd": "simulator_stop"})

    def release_control(self) -> bool:
        """Вернуть управление пульту."""
        self._active_move = None
        return self._send({"cmd": "release"})

    # ------------------------------------------------------------------

    def _heartbeat(self) -> None:
        """
        Шлёт heartbeat каждые 150 мс — чаще, чем сторожевой таймер на
        телефоне (1 с). Если активна команда движения, повторяет её:
        Virtual Stick ждёт непрерывный поток, разовая команда затухает.
        """
        while self._running:
            time.sleep(self.heartbeat_interval)
            if self._conn is None:
                continue
            move = self._active_move
            self._send(move if move is not None else {"cmd": "heartbeat"})

    def _status(self, message: str) -> None:
        if self.on_status:
            self.on_status(message)

    def _run(self) -> None:
        try:
            server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.bind((self.host, self.port))
            server.listen(1)
            server.settimeout(1.0)
            self._server = server
        except OSError as exc:
            self._status(f"Не удалось занять порт команд {self.port}: {exc}")
            self._running = False
            return

        self._status(f"Канал команд слушает порт {self.port}")

        while self._running:
            try:
                conn, addr = self._server.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            conn.settimeout(1.0)
            with self._lock:
                self._conn = conn
            self.connected = True
            self._status(f"Телефон на связи (команды): {addr[0]}")

            buffer = b""
            try:
                while self._running:
                    try:
                        data = conn.recv(4096)
                    except socket.timeout:
                        continue
                    if not data:
                        break

                    buffer += data
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            message = json.loads(line.decode("utf-8"))
                        except (ValueError, UnicodeDecodeError):
                            continue
                        if self.on_telemetry:
                            self.on_telemetry(message)
            except OSError:
                pass
            finally:
                self.connected = False
                with self._lock:
                    self._conn = None
                try:
                    conn.close()
                except OSError:
                    pass
                if self._running:
                    self._status("Канал команд разорван, жду телефон...")