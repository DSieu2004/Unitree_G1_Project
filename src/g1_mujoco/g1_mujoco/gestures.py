"""15 động tác tay. Quỹ đạo tự viết theo tên trong SDK của Unitree, không phải bản gốc."""
import numpy as np

from .model import CONTROL_DT

ARMS = slice(15, 29)
MIRROR_ARM = np.array([1, -1, -1, 1, -1, 1, -1])
# Tư thế một tay, theo chiều tay trái: vai pitch, roll, yaw, khuỷu, cổ tay roll, pitch, yaw [rad]
REST = (0, .25, 0, .97, .15, 0, 0)
WAVE_IN, WAVE_OUT = (-1.4, .4, -.2, -.2, 1.5, 0, 0), (-1.4, .4, .7, -.2, 1.5, 0, 0)
SHAKE_UP, SHAKE_DOWN = (-.6, .1, 0, .15, 0, 0, 0), (-.5, .1, 0, .5, 0, 0, 0)
CLAP_OPEN, CLAP_SHUT = (-.6, .1, .2, .1, 0, 0, 0), (-.6, .1, -.25, .1, 0, 0, 0)
HUG_OPEN, HUG_SHUT = (-1.2, .9, 0, 1.1, 0, 0, 0), (-1.2, .35, -.6, .5, 0, 0, 0)
FOLD, HANDS_UP = (-.3, .4, 0, -.9, 0, 0, 0), (-2.6, .6, 0, 1.4, 0, 0, 0)
FIVE_BACK, FIVE_HIT = (-1.7, .25, 0, -.2, 1.5, 0, 0), (-1.8, .2, 0, .5, 1.5, 0, 0)

FACE_WAVE_IN, FACE_WAVE_OUT = (-.8, .3, -.2, -.9, 1.5, 0, 0), (-.8, .3, .5, -.9, 1.5, 0, 0)
KISS, BLOW = (-.76, .69, -.67, -.57, -1.3, -.5, -.19), (-.9, .46, -.27, .24, -1.95, -.39, .4)
KISS_BOTH = (-.76, .69, -.5, -.57, -1.3, -.5, -.19)  # hai bàn tay cách nhau để không chạm
HEART, HALF_HEART = (-2.73, 1.33, -1.25, .25, -1.36, -.05, -.89), (-2.64, 1.43, -1.2, -.02, -1.35, -.05, -.8)
NO_IN, NO_OUT = (-.77, .38, -.65, .53, 1.12, .23, 1.2), (-.77, .38, -.05, .53, 1.12, .23, 1.2)
X_BACK, X_FRONT = (-.83, .03, -.6, -.04, .62, -.42, .3), (-1.25, -.01, -.42, .94, .68, -.91, .59)


def both(pose):
    return pose, pose


def right(pose):
    return REST, pose


# Tên: [(thời gian đi tới [s], (tay trái, tay phải)), ...]; cuối cùng tự về REST.
# Tay giơ qua đầu thì gập (FOLD) trước, giơ thẳng nhanh sẽ ngã.
GESTURES = {
    # Trang 1
    "High wave": [(1, right(WAVE_IN))] + [(.45, right(WAVE_OUT)), (.45, right(WAVE_IN))] * 4,
    "Shake hand": [(1, right(SHAKE_UP)), (1, right(SHAKE_UP))]
    + [(.35, right(SHAKE_DOWN)), (.35, right(SHAKE_UP))] * 4 + [(.5, right(SHAKE_UP))],
    "Clap": [(1, both(CLAP_OPEN))] + [(.25, both(CLAP_SHUT)), (.25, both(CLAP_OPEN))] * 6,
    "Hands up": [(1, both(FOLD)), (1.5, both(HANDS_UP)), (1.5, both(HANDS_UP)), (1.5, both(FOLD))],
    "Hug": [(1.2, both(HUG_OPEN)), (.5, both(HUG_OPEN)), (1, both(HUG_SHUT)), (1.5, both(HUG_SHUT)),
            (.8, both(HUG_OPEN))],
    "High five": [(1, right(FIVE_BACK)), (.5, right(FIVE_BACK)), (.3, right(FIVE_HIT)),
                  (.8, right(FIVE_HIT)), (.4, right(FIVE_BACK))],
    # Trang 2
    "Face wave": [(1, right(FACE_WAVE_IN))] + [(.4, right(FACE_WAVE_OUT)), (.4, right(FACE_WAVE_IN))] * 4,
    "Two-hand kiss": [(1.3, both(KISS_BOTH)), (.6, both(KISS_BOTH)), (.8, both(BLOW)), (1, both(BLOW))],
    "Left kiss": [(1.3, (KISS, REST)), (.6, (KISS, REST)), (.8, (BLOW, REST)), (1, (BLOW, REST))],
    "Right kiss": [(1.3, right(KISS)), (.6, right(KISS)), (.8, right(BLOW)), (1, right(BLOW))],
    "Heart": [(1, both(FOLD)), (1.5, both(HANDS_UP)), (1, both(HEART)), (2, both(HEART)),
              (1, both(HANDS_UP)), (1.5, both(FOLD))],
    "Right heart": [(1, right(FOLD)), (1.5, right(HANDS_UP)), (1, right(HALF_HEART)),
                    (2, right(HALF_HEART)), (1, right(HANDS_UP)), (1.5, right(FOLD))],
    # Trang 3
    "Right hand up": [(1, right(FOLD)), (1.5, right(HANDS_UP)), (1.5, right(HANDS_UP)), (1.5, right(FOLD))],
    "Reject": [(1, right(NO_IN))] + [(.35, right(NO_OUT)), (.35, right(NO_IN))] * 4,
    # Tay trái vào trước, tay phải bắt chéo phía ngoài, để hai tay không vướng nhau
    "X-ray": [(1, both(CLAP_OPEN)), (.7, (X_BACK, CLAP_OPEN)), (.7, (X_BACK, X_FRONT)),
              (2, (X_BACK, X_FRONT)), (.7, (X_BACK, CLAP_OPEN)), (.7, both(CLAP_OPEN))],
}
GESTURE_KEYS = "789;'/"
PAGES = [list(GESTURES)[i:i + 6] for i in range(0, len(GESTURES), 6)]
ARMS_DEFAULT = np.r_[REST, np.array(REST) * MIRROR_ARM]


class Gesture:
    """Nội suy mượt góc 14 khớp tay qua các tư thế; bắt đầu từ góc tay hiện tại."""

    def __init__(self, name, arms):
        self.name = name
        frames = GESTURES[name] + [(1.2, both(REST))]
        self.poses = [arms] + [np.r_[left, np.array(right) * MIRROR_ARM] for _, (left, right) in frames]
        self.times = np.cumsum([0] + [t for t, _ in frames])
        self.t = 0.0

    @property
    def done(self):
        return self.t >= self.times[-1]

    def target(self):
        self.t += CONTROL_DT
        i = min(np.searchsorted(self.times, self.t), len(self.times) - 1)
        a = min((self.t - self.times[i - 1]) / (self.times[i] - self.times[i - 1]), 1)
        a = (1 - np.cos(np.pi * a)) / 2
        return (1 - a) * self.poses[i - 1] + a * self.poses[i]
