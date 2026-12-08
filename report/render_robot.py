"""Chụp robot trong bốn chế độ (không cần cửa sổ) cho Hình 1 của báo cáo."""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from g1_mujoco.robot import DANCE, G1, GETUP, LIMP, STAND, WALK

g = G1(log=lambda text: None, world="empty")
g.model.vis.global_.offwidth, g.model.vis.global_.offheight = 1280, 960
renderer = mujoco.Renderer(g.model, 720, 480)
camera = mujoco.MjvCamera()
camera.distance, camera.azimuth, camera.elevation = 2.4, 140, -12


def shot(steps):
    for _ in range(steps):
        g.step()
    camera.lookat[:] = [*g.data.qpos[:2], 0.68]
    renderer.update_scene(g.data, camera)
    return renderer.render()


g.set_mode(STAND)
frames = [shot(100)]
g.set_mode(WALK)
g.walk.command[0] = 0.8
frames.append(shot(170))
g.reset()
g.set_mode(DANCE)
frames.append(shot(500))
g.reset()
g.set_mode(LIMP)
shot(150)
g.set_mode(GETUP)
frames.append(shot(45))
Image.fromarray(np.hstack(frames)).save(Path(__file__).resolve().parent / "figures/modes.png")
