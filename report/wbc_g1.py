"""Whole-Body Control tối giản: G1 đứng hai chân, không dùng policy. Chỉ chạy trong MuJoCo, không mở cửa sổ.

source install/setup.bash
python3 report/wbc_g1.py --sway 0.05 --squat 0.06
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import osqp
from scipy import sparse

from g1_mujoco.robot import G1

MU = 0.6                       # friction cone dùng trong QP (ma sát thật trong mô phỏng là 1.0)
W_COM, W_ROT = 10.0, 5.0      # trọng số task CoM và task giữ hông thẳng
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")


class WBC:
    def __init__(self, model, data, w_pose):
        self.w_pose = w_pose
        self.m, self.d = model, data
        self.limit = model.actuator_forcerange[:, 1]
        self.x, self.failed = np.zeros(model.nv + 32), 0
        self.pelvis = model.body("pelvis").id
        self.q0 = data.qpos[7:36].copy()
        self.points = []  # (body, vị trí trong body, chân) của 8 điểm tiếp xúc
        for side, name in enumerate(FEET):
            body = model.body(name).id
            for g in range(model.ngeom):
                if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
                    self.points.append((body, model.geom_pos[g] - [0, 0, model.geom_size[g, 0]], side))
        # Bàn chân cứng chỉ có 6 bậc tự do nên chỉ khóa 6 trong 12 tọa độ của 4 điểm
        self.free = np.array([12 * f + i for f in (0, 1) for i in self.independent(f)])
        # Mỗi lực = tổng không âm của 4 cạnh friction cone, nên luôn nằm trong cone
        s = MU / np.sqrt(2)
        self.edges = np.array([[s, s, 1], [s, -s, 1], [-s, s, 1], [-s, -s, 1]]).T

    def independent(self, side):
        """Chọn 6 tọa độ điểm tiếp xúc độc lập với nhau của một bàn chân."""
        chosen, rows = [], np.zeros((0, 6))
        for i, (_, p, _) in enumerate([x for x in self.points if x[2] == side]):
            skew = np.array([[0, p[2], -p[1]], [-p[2], 0, p[0]], [p[1], -p[0], 0]])
            for axis, row in enumerate(np.hstack([np.eye(3), 10 * skew])):
                if len(chosen) < 6 and np.linalg.svd(np.vstack([rows, row]), compute_uv=False).min() > 0.05:
                    rows, chosen = np.vstack([rows, row]), chosen + [3 * i + axis]
        return chosen

    def solve(self, com_ref, vel_ref, acc_ref):
        m, d, nv = self.m, self.d, self.m.nv
        M = np.zeros((nv, nv))
        mujoco.mj_fullM(m, d, M)
        h = d.qfrc_bias - d.qfrc_passive
        # Jacobian của 8 điểm tiếp xúc
        Jc, jac = [], np.zeros((3, nv))
        for body, local, _ in self.points:
            mujoco.mj_jac(m, d, jac, None, d.xpos[body] + d.xmat[body].reshape(3, 3) @ local, body)
            Jc.append(jac.copy())
        force = np.hstack([J.T @ self.edges for J in Jc])  # J^T f = force @ beta
        Jc = np.vstack(Jc)
        # Task 1: CoM
        Jcom = np.zeros((3, nv))
        mujoco.mj_jacSubtreeCom(m, d, Jcom, self.pelvis)
        com, com_vel = d.subtree_com[self.pelvis], Jcom @ d.qvel
        a_com = acc_ref + 60 * (com_ref - com) + 15 * (vel_ref - com_vel)
        # Task 2: giữ hông thẳng
        err = np.zeros(3)
        mujoco.mju_quat2Vel(err, d.qpos[3:7], 1)
        a_rot = -100 * err - 20 * d.qvel[3:6]
        # Task 3: giữ tư thế các khớp
        a_pose = 50 * (self.q0 - d.qpos[7:36]) - 10 * d.qvel[6:35]
        # QP với ẩn x = [gia tốc 35 bậc tự do, 32 hệ số lực beta]
        n, nc = force.shape[1], len(Jc)
        eye = np.eye(nv)
        tasks = [(W_COM, Jcom, a_com), (W_ROT, eye[3:6], a_rot), (self.w_pose, eye[6:35], a_pose)]
        P, q = np.diag(np.r_[np.full(nv, 1e-6), np.full(n, 1e-5)]), np.zeros(nv + n)
        for w, J, a in tasks:          # w * |J acc - a|^2
            P[:nv, :nv] += w * J.T @ J
            q[:nv] -= w * J.T @ a
        dynamics = np.hstack([M, -force])  # M acc + h - J^T f: 6 hàng đầu = 0, 29 hàng sau = mô-men
        contact = np.hstack([Jc, np.zeros((nc, n))])
        A = np.vstack([dynamics, contact[self.free], np.hstack([np.zeros((n, nv)), np.eye(n)])])
        stop = -20 * (Jc @ d.qvel)[self.free]
        low = np.r_[-h[:6], -self.limit - h[6:35], stop, np.zeros(n)]
        high = np.r_[-h[:6], self.limit - h[6:35], stop, np.full(n, np.inf)]
        solver = osqp.OSQP()
        solver.setup(sparse.csc_matrix(np.triu(P)), q, sparse.csc_matrix(A), low, high, verbose=False,
                     eps_abs=1e-4, eps_rel=1e-5, max_iter=4000, polishing=False)
        solver.warm_start(x=self.x)
        result = solver.solve(raise_error=False)
        if result.info.status_val in (1, 2):
            self.x = result.x
        else:
            self.failed += 1           # QP vô nghiệm: dùng lại lời giải trước
        acc, beta = self.x[:nv], self.x[nv:]
        tau = (dynamics @ self.x + h)[6:35]
        fz = beta.reshape(len(self.points), 4).sum(1)
        return tau, [fz[[p[2] == s for p in self.points]].sum() for s in (0, 1)]


def run(sway, squat, push, w_pose, seconds=8.0):
    g = G1(log=lambda text: None, world="empty")
    m, d = g.model, g.data
    for _ in range(100):
        g.step()                # cho policy đứng yên 2 giây rồi mới giao cho WBC
    m.actuator_gainprm[:, 0], m.actuator_biasprm[:, :3] = 1, 0  # từ đây ctrl là mô-men
    mujoco.mj_forward(m, d)
    wbc, start, rows = WBC(m, d, w_pose), d.subtree_com[g.pelvis].copy(), []
    start[:2] = np.mean([d.xpos[b] + d.xmat[b].reshape(3, 3) @ p for b, p, _ in wbc.points], axis=0)[:2]
    w = 2 * np.pi / 4
    for k in range(int(seconds / m.opt.timestep)):
        t = k * m.opt.timestep
        if k == int(5 / m.opt.timestep):
            d.qvel[1] += push
        ref = start + np.array([0, sway * np.sin(w * t), -squat * (1 - np.cos(w * t)) / 2])
        vel = np.array([0, sway * w * np.cos(w * t), -squat * w * np.sin(w * t) / 2])
        acc = np.array([0, -sway * w * w * np.sin(w * t), -squat * w * w * np.cos(w * t) / 2])
        mujoco.mj_fwdPosition(m, d)
        mujoco.mj_fwdVelocity(m, d)
        mujoco.mj_passive(m, d)
        tau, fz = wbc.solve(ref, vel, acc)
        d.ctrl[:] = np.clip(tau, -wbc.limit, wbc.limit)
        rows.append([t, *(ref - start), *(d.subtree_com[g.pelvis] - start), *fz, *d.ctrl[[3, 9]]])
        mujoco.mj_step(m, d)
        if g.fallen():
            break
    return np.array(rows), g.fallen(), wbc.failed


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--sway", type=float, default=0.05, help="biên độ đưa CoM sang hai bên [m]")
    p.add_argument("--squat", type=float, default=0.06, help="độ sâu khuỵu gối [m]")
    p.add_argument("--push", type=float, default=0.0, help="cú đẩy ngang [m/s] ở giây thứ 5")
    p.add_argument("--pose", type=float, default=0.001, help="trọng số task giữ tư thế khớp")
    a = p.parse_args()
    r, fell, failed = run(a.sway, a.squat, a.push, a.pose)
    e = 100 * np.abs(r[500:, 1:4] - r[500:, 4:7])
    print(f"{'NGÃ ở giây %.1f' % r[-1, 0] if fell else 'Đứng vững'}. Sai lệch CoM trung bình: "
          f"ngang {e[:, 1].mean():.2f} cm, cao {e[:, 2].mean():.2f} cm. Mô-men gối lớn nhất {abs(r[:, 9:]).max():.0f} Nm. QP lỗi {failed} lần")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})
    fig, ax = plt.subplots(3, 1, figsize=(6.3, 4.6), sharex=True, constrained_layout=True)
    for i, (x, name, c) in enumerate(((2, "ngang", "#1f6fb4"), (3, "cao", "#d1622b"))):
        ax[0].plot(r[:, 0], 100 * r[:, x + 3], color=c, label=f"CoM {name}")
        ax[0].plot(r[:, 0], 100 * r[:, x], color="#333333", ls="--", lw=1, label="đích" if i else None)
    for i, (name, c) in enumerate((("chân trái", "#1f6fb4"), ("chân phải", "#d1622b"))):
        ax[1].plot(r[:, 0], r[:, 7 + i], color=c, label=name)
        ax[2].plot(r[:, 0], r[:, 9 + i], color=c)
    ax[0].set_ylabel("CoM [cm]"), ax[1].set_ylabel("lực đỡ [N]"), ax[2].set_ylabel("mô-men gối [Nm]")
    ax[2].set(xlabel="thời gian [s]", xlim=(0, r[-1, 0]))
    for x in ax[:2]:
        x.legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1))
    out = Path(__file__).resolve().parent / "figures/wbc.pdf"
    fig.savefig(out)
    print("Hình:", out)
