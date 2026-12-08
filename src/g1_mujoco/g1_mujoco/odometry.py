"""Odometry có sai số tích lũy như robot thật: đi càng xa càng lệch."""
import numpy as np

# Sai số khi drift = 1
SCALE_ERROR = 0.02    # quãng đường dài hơn thật 2 %
TURN_ERROR = 0.02     # góc quay lớn hơn thật 2 %
VEER = 0.01           # đi tới mỗi mét thì lệch hướng 0.01 rad
POSITION_NOISE = 0.01  # [m] sau mỗi mét, ngẫu nhiên
YAW_NOISE = 0.005      # [rad] sau mỗi mét, ngẫu nhiên


def yaw_of(quat):
    w, x, y, z = quat
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Odometry2D:
    """Cộng dồn chuyển động thật (x, y, yaw) kèm sai số. drift = 0: đúng tuyệt đối."""

    def __init__(self, pose, drift):
        self.true = np.array(pose, dtype=float)
        self.pose = self.true.copy()
        self.drift = drift
        self.random = np.random.default_rng()

    def update(self, pose):
        pose = np.array(pose, dtype=float)
        dx, dy, turn = pose - self.true
        turn = (turn + np.pi) % (2 * np.pi) - np.pi
        cos, sin = np.cos(self.true[2]), np.sin(self.true[2])
        move = np.array([cos * dx + sin * dy, cos * dy - sin * dx])  # theo hướng robot
        self.true = pose

        spread = np.sqrt(np.hypot(*move))
        turn += self.drift * (TURN_ERROR * turn + VEER * move[0] + YAW_NOISE * spread * self.random.normal())
        move = move * (1 + self.drift * SCALE_ERROR) + self.drift * POSITION_NOISE * spread * self.random.normal(size=2)
        cos, sin = np.cos(self.pose[2]), np.sin(self.pose[2])
        self.pose += cos * move[0] - sin * move[1], sin * move[0] + cos * move[1], turn
        return self.pose
