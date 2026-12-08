"""Thử nghiệm bộ điều khiển đi bộ, không cần cửa sổ. Dùng cho phần bài tập trong báo cáo.

source install/setup.bash
python3 report/thu_nghiem.py --vx 0.5 --push 1.0
"""
import argparse
from collections import deque

import numpy as np

from g1_mujoco.robot import G1, WALK

p = argparse.ArgumentParser()
p.add_argument("--vx", type=float, default=0.0, help="lệnh tốc độ tới [m/s]")
p.add_argument("--push", type=float, default=0.0, help="cú đẩy ngang: cộng thêm vận tốc [m/s] ở giây thứ 4")
p.add_argument("--kp", type=float, default=1.0, help="nhân kp của mọi khớp")
p.add_argument("--kd", type=float, default=1.0, help="nhân kd của mọi khớp")
p.add_argument("--delay", type=int, default=0, help="số chu kỳ 20 ms mà cảm biến tới trễ")
p.add_argument("--friction", type=float, help="hệ số ma sát của chân và sàn")
a = p.parse_args()

g = G1(log=lambda text: None, world="empty")
if a.friction is not None:
    g.model.geom_friction[:, 0] = a.friction
g.set_mode(WALK)
g.set_gains(a.kp * g.walk.kp, a.kd * g.walk.kd)
g.walk.command[0] = a.vx
read, history = g.state, deque(maxlen=a.delay + 1)


def late_state():
    history.append([np.copy(x) for x in read()])
    return history[0]


g.state = late_state
for k in range(500):
    if k == 200:
        g.data.qvel[1] += a.push
    g.step()
    if g.mode != WALK:
        print(f"NGÃ ở giây {k * 0.02:.1f}")
        break
else:
    x, y = g.data.qpos[:2]
    print(f"Đứng vững 10 giây. Đi được x = {x:.2f} m, y = {y:.2f} m")
