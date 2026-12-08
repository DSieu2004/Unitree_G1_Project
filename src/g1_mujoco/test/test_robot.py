"""Kiểm tra nhanh trong mô phỏng, không cần cửa sổ: colcon test --packages-select g1_mujoco"""
import math

import numpy as np
import pytest

from g1_mujoco.gestures import GESTURES
from g1_mujoco.lidar import POSITION, SCAN_BEAMS, Mid360, flat_scan
from g1_mujoco.model import CONTROL_DT
from g1_mujoco.odometry import Odometry2D
from g1_mujoco.robot import DANCE, G1, GANGNAM, LIMP, STAND, WALK


@pytest.fixture(scope="module")
def robot():
    return G1(log=lambda text: None)


@pytest.fixture(autouse=True)
def stand(robot):
    robot.reset()


def run(robot, seconds):
    for _ in range(round(seconds / CONTROL_DT)):
        robot.step()


def standing(robot):
    return robot.mode == STAND and not robot.fallen()


def test_lidar_sees_corridor(robot):
    """Robot đứng giữa hành lang: hai vách cách 1.52 m, sàn phẳng ở dưới, không thấy thân mình."""
    run(robot, 1)
    lidar = Mid360(robot.model, 20_000)
    points = lidar.scan(robot.data.qpos)
    torso = lidar.data.body("torso_link")
    rotation = torso.xmat.reshape(3, 3)
    world = torso.xpos + (points @ lidar.mount.T + POSITION) @ rotation.T
    ahead = world[(abs(world[:, 0]) < 0.5) & (world[:, 2] > 0.3)]
    assert len(points) > 10_000 and len(ahead) > 500
    assert abs(np.median(ahead[ahead[:, 1] > 0, 1]) - 1.52) < 0.02
    assert abs(np.median(ahead[ahead[:, 1] < 0, 1]) + 1.52) < 0.02
    assert abs(ahead[:, 1]).min() > 1.4
    floor = world[world[:, 2] < 0.1]
    assert len(floor) > 1000 and abs(np.median(floor[:, 2])) < 0.01


def test_flat_scan(robot):
    """/scan ở giữa hành lang: trái và phải 1.52 m, phía sau 8 m."""
    run(robot, 1)
    lidar = Mid360(robot.model, 20_000)
    ranges = flat_scan(lidar.footprint_points(lidar.scan(robot.data.qpos)))
    right, left = ranges[SCAN_BEAMS // 4], ranges[SCAN_BEAMS * 3 // 4]
    assert abs(left + right - 3.04) < 0.06 and abs(ranges[0] - 8) < 0.15


@pytest.mark.parametrize("drift, low, high", [(0, 0, 1e-9), (1, 0.1, 2)])
def test_odometry_drift(drift, low, high):
    """Đi một vòng tròn bán kính 2 m về chỗ cũ."""
    odometry = Odometry2D((2, 0, np.pi / 2), drift)
    for angle in np.linspace(0, 2 * np.pi, 1000):
        pose = odometry.update((2 * np.cos(angle), 2 * np.sin(angle), angle + np.pi / 2))
    assert low <= np.hypot(pose[0] - 2, pose[1]) <= high


def test_walk(robot):
    robot.set_mode(WALK)
    robot.walk.command[0] = 0.5
    run(robot, 10)
    assert robot.data.qpos[0] > 3 and not robot.fallen()


def test_stands_still_after_walking(robot):
    robot.move(0, 1)
    run(robot, 4)
    robot.walk.command[:] = 0
    run(robot, 3)
    start = robot.data.qpos[:2].copy()
    run(robot, 30)
    assert np.hypot(*(robot.data.qpos[:2] - start)) < 0.03


@pytest.mark.parametrize("axis, direction", [(a, d) for a in range(3) for d in (1, -1)])
def test_one_key_press_moves(robot, axis, direction):
    robot.move(axis, direction)
    run(robot, 4)
    w, x, y, z = robot.data.qpos[3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    moved = (*robot.data.qpos[:2], yaw)[axis] * direction
    assert moved > 0.5 and not robot.fallen()


@pytest.mark.parametrize("mode", [DANCE, GANGNAM])
def test_dance(robot, mode):
    robot.set_mode(mode)
    run(robot, 27)
    assert standing(robot)


def test_get_up(robot):
    robot.set_mode(LIMP)
    run(robot, 3)
    assert robot.fallen()
    robot.set_mode(STAND)
    run(robot, 20)
    assert standing(robot)


@pytest.mark.parametrize("name", GESTURES)
def test_gesture(robot, name):
    run(robot, 1)
    robot.start_gesture(name)
    run(robot, 15)
    assert standing(robot) and robot.gesture is None and robot.pending_gesture is None
