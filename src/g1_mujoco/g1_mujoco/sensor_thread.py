"""Luồng riêng cho cảm biến nặng, để không làm chậm vòng điều khiển 20 ms."""
import threading

import rclpy
from rclpy._rclpy_pybind11 import RCLError


class SensorThread:
    """Lớp con chép trạng thái robot rồi gọi start_frame(); luồng riêng sẽ gọi produce() một lần."""

    def __init__(self):
        self.frame_ready = threading.Event()  # đang bật: dữ liệu đã chép thuộc về luồng riêng
        self.closing = False
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def busy(self):
        return self.frame_ready.is_set()

    def start_frame(self):
        self.frame_ready.set()

    def produce(self):
        raise NotImplementedError

    def run(self):
        while self.frame_ready.wait() and not self.closing:
            try:
                self.produce()
            except RCLError:
                if rclpy.ok():  # không phải do ROS2 đang tắt
                    raise
                return
            self.frame_ready.clear()

    def close(self):
        self.closing = True
        self.frame_ready.set()
        self.thread.join(timeout=2)
