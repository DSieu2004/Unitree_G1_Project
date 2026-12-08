"""Chạy các policy ONNX. Cách tính observation theo State_RLBase.cpp và State_Mimic.cpp của Unitree."""
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime as ort
import yaml

from .model import CONTROL_DT


def rot(axis, angle):
    q, m = np.zeros(4), np.zeros(9)
    mujoco.mju_axisAngle2Quat(q, np.array(axis, dtype=float), angle)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def torso_rot(root_quat, q):
    """Hướng thân trên = hướng hông * 3 khớp eo (yaw, roll, pitch)."""
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, root_quat)
    return m.reshape(3, 3) @ rot((0, 0, 1), q[12]) @ rot((1, 0, 0), q[13]) @ rot((0, 1, 0), q[14])


def gravity_in_body(quat):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, quat)
    return m.reshape(3, 3).T @ [0, 0, -1]


def yaw_rot(r):
    return rot((0, 0, 1), np.arctan2(r[1, 0], r[0, 0]))


class Policy:
    """Phần chung: đọc deploy.yaml, lưu lịch sử observation, chạy ONNX."""

    def __init__(self, folder):
        self.cfg = yaml.safe_load((folder / "params/deploy.yaml").read_text())
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.net = ort.InferenceSession(str(folder / "exported/policy.onnx"), options,
                                        providers=["CPUExecutionProvider"])
        self.ids = np.array(self.cfg["joint_ids_map"])  # thứ tự policy -> thứ tự motor
        self.kp = np.array(self.cfg["stiffness"])
        self.kd = np.array(self.cfg["damping"])
        self.default = np.array(self.cfg["default_joint_pos"])
        action = self.cfg["actions"]["JointPositionAction"]
        self.scale, self.offset = np.array(action["scale"]), np.array(action["offset"])

    def reset(self, quat, gyro, q, dq):
        self.action = np.zeros(len(self.ids))
        self.history = {}

    def terms(self, quat, gyro, q, dq):
        return {"base_ang_vel": gyro, "joint_pos_rel": q[self.ids] - self.default,
                "joint_vel_rel": dq[self.ids], "last_action": self.action,
                "projected_gravity": gravity_in_body(quat)}

    def act(self, quat, gyro, q, dq):
        terms = self.terms(quat, gyro, q, dq)
        obs = []
        for name, cfg in self.cfg["observations"].items():
            value = terms[name] * np.array(cfg["scale"])
            n = cfg["history_length"]
            hist = self.history.setdefault(name, deque([value] * n, maxlen=n))
            hist.append(value)
            obs.extend(hist)
        obs = np.concatenate(obs).astype(np.float32)[None]
        self.action = self.net.run(None, {"obs": obs})[0][0].astype(float)
        target = np.zeros(29)
        target[self.ids] = self.action * self.scale + self.offset
        return target


class WalkPolicy(Policy):
    """command = vx, vy [m/s], yaw [rad/s]."""
    MIN_SPEED = 0.3  # lệnh chậm hơn mức này thì policy chỉ đứng yên
    TURN_RESPONSE = 0.62  # robot chỉ quay được chừng này phần của lệnh yaw
    TURN = 0.8       # cấu hình gốc chỉ ±0.2, gần như không rẽ; trong mô phỏng ±0.8 vẫn vững

    # Lệnh để xoay tại chỗ, dò bằng mô phỏng: quay khoảng 0.57 rad/s, phần vx và vy bù cho robot
    # khỏi trôi đi. Lệnh yaw đơn thuần thì robot không nhấc chân, hoặc trôi ngang cả mét.
    SPIN_LEFT, SPIN_RIGHT = (0.3, -0.1, 1.0), (-0.1, 0.0, -1.0)

    def __init__(self, folder):
        super().__init__(folder)
        ranges = self.cfg["commands"]["base_velocity"]["ranges"]
        self.limits = np.array([ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        self.limits[2] = -self.TURN, self.TURN
        self.command = np.zeros(3)

    def reset(self, *state):
        super().reset(*state)
        self.command = np.zeros(3)

    def effective_command(self):
        """Lệnh đưa vào policy: nâng lệnh quá nhỏ lên mức robot chịu bước."""
        vx, vy, yaw = self.command
        speed = np.hypot(vx, vy)
        if speed >= self.MIN_SPEED:
            return self.command
        if speed >= 0.05:
            scale = self.MIN_SPEED / speed
            return np.array([vx * scale, vy * scale, yaw])
        if abs(yaw) >= 0.05:
            return np.array(self.SPIN_LEFT if yaw > 0 else self.SPIN_RIGHT)
        return np.zeros(3)

    def terms(self, quat, gyro, q, dq):
        return super().terms(quat, gyro, q, dq) | {"velocity_commands": self.effective_command()}


class GetUpPolicy(Policy):
    """Policy cho bản 23 DoF. mirror=True: làm động tác đối xứng trái/phải."""
    mirror = False
    # Đổi motor trái <-> phải; khớp roll và yaw đổi dấu
    SWAP = np.r_[6:12, 0:6, 12:15, 22:29, 15:22]
    SIGN = np.array([1, -1, -1, 1, 1, -1] * 2 + [-1, -1, 1] + [1, -1, -1, 1, -1, 1, -1] * 2)

    def __init__(self, folder):
        super().__init__(folder)
        kp, kd = np.full(29, 40.0), np.full(29, 1.0)
        kp[[13, 14]], kd[[13, 14]] = 200, 5
        kp[self.ids], kd[self.ids] = self.kp, self.kd
        self.kp, self.kd = kp, kd

    def flip(self, joints):
        return joints[self.SWAP] * self.SIGN

    def act(self, quat, gyro, q, dq):
        if not self.mirror:
            return super().act(quat, gyro, q, dq)
        return self.flip(super().act(quat * [1, -1, 1, -1], gyro * [-1, 1, -1],
                                     self.flip(q), self.flip(dq)))


class DancePolicy(Policy):
    def __init__(self, folder, fsm_cfg):
        super().__init__(folder)
        motion = np.loadtxt(folder / "params" / Path(fsm_cfg["motion_file"]).name, delimiter=",")
        self.fps, self.start, self.end = fsm_cfg["fps"], fsm_cfg["time_start"], fsm_cfg["time_end"]
        self.quat = motion[:, [6, 3, 4, 5]]  # xyzw -> wxyz
        self.pos = motion[:, 7:]
        self.vel = np.diff(self.pos, axis=0, append=self.pos[-1:]) * self.fps

    def sample(self, t):
        x = min(t * self.fps, len(self.pos) - 1.001)
        i, a = int(x), x % 1
        q0, q1 = self.quat[i], self.quat[i + 1]
        quat = (1 - a) * q0 + a * (q1 if q0 @ q1 > 0 else -q1)
        return (quat / np.linalg.norm(quat), (1 - a) * self.pos[i] + a * self.pos[i + 1],
                (1 - a) * self.vel[i] + a * self.vel[i + 1])

    def reset(self, quat, gyro, q, dq):
        super().reset(quat, gyro, q, dq)
        self.t = self.start
        ref_quat, ref_pos, _ = self.sample(self.t)
        # Xoay điệu nhảy theo hướng robot đang quay mặt
        self.align = yaw_rot(torso_rot(quat, q)) @ yaw_rot(torso_rot(ref_quat, ref_pos)).T

    @property
    def done(self):
        return self.t >= self.end

    def terms(self, quat, gyro, q, dq):
        ref_quat, ref_pos, ref_vel = self.sample(self.t)
        self.t += CONTROL_DT
        relative = torso_rot(quat, q).T @ self.align @ torso_rot(ref_quat, ref_pos)
        return super().terms(quat, gyro, q, dq) | {
            "motion_command": np.concatenate([ref_pos[self.ids], ref_vel[self.ids]]),
            "motion_anchor_ori_b": relative[:, :2].ravel()}
