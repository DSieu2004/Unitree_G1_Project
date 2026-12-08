"""Chạy robot trong MuJoCo (không cần cửa sổ) và vẽ các hình số liệu cho báo cáo.

source install/setup.bash && python3 report/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from g1_mujoco.odometry import yaw_of
from g1_mujoco.robot import DANCE, G1, WALK

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
LEFT, RIGHT, INK = "#1f6fb4", "#d1622b", "#333333"
KNEE = 3  # motor gối trái
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "legend.frameon": False})


def feet(g):
    """Lực đứng ở từng bàn chân và tâm áp lực CoP của cả hai chân."""
    m, d = g.model, g.data
    ids = {m.body("left_ankle_roll_link").id: 0, m.body("right_ankle_roll_link").id: 1}
    force, moment, wrench = np.zeros(2), np.zeros(2), np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        for body in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
            if body in ids:
                mujoco.mj_contactForce(m, d, i, wrench)
                force[ids[body]] += wrench[0]
                moment += wrench[0] * c.pos[:2]
    return force, moment / max(force.sum(), 1e-6)


def walk():
    """Đi thẳng 0.5 m/s, ghi từng bước vật lý 2 ms."""
    g = G1(log=lambda text: None, world="empty")
    m, d = g.model, g.data
    g.set_mode(WALK)
    g.walk.command[0] = 0.5
    for _ in range(300):
        g.step()
    log, substeps = [], g.substeps
    g.substeps = 1
    for k in range(120):
        before = g.state()
        g.step()
        for s in range(substeps):
            if s:
                mujoco.mj_step(m, d)
            force, cop = feet(g)
            mujoco.mj_comPos(m, d)
            mujoco.mj_subtreeVel(m, d)
            log.append([d.time, *force, *cop, *d.subtree_com[g.pelvis], *d.subtree_linvel[g.pelvis],
                        d.qpos[g.pose.qadr[KNEE]], d.qvel[g.pose.vadr[KNEE]], d.ctrl[KNEE], d.actuator_force[KNEE],
                        d.body("left_ankle_roll_link").xpos[1], d.body("right_ankle_roll_link").xpos[1]])
        if k == 40:
            a = g.walk.action[list(g.walk.ids).index(KNEE)]
            q, dq = before[2][KNEE], before[3][KNEE]
            target = 0.3 + 0.25 * a
            print(f"ví dụ gối trái: a={a:.3f} q*={target:.3f} q={q:.3f} dq={dq:.3f} "
                  f"tau={150 * (target - q) - 4 * dq:.1f} Nm")
    return g, np.array(log)


def gait_figure(g, log):
    t = log[:, 0] - log[0, 0]
    weight = g.model.body_subtreemass[g.pelvis] * 9.81
    fig, ax = plt.subplots(3, 1, figsize=(6.3, 5.4), sharex=True, constrained_layout=True)
    ax[0].plot(t, log[:, 1], color=LEFT, label="chân trái")
    ax[0].plot(t, log[:, 2], color=RIGHT, label="chân phải")
    ax[0].axhline(weight, color=INK, ls=":", lw=1, label="trọng lượng robot")
    ax[0].set(ylabel="lực đỡ [N]", ylim=(0, np.percentile(log[:, 1:3], 99.5) * 1.1))
    ax[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(.5, 1))
    ax[1].plot(t, log[:, 13], color=INK, ls="--", lw=1, label="góc đích $q^*$ (policy)")
    ax[1].plot(t, log[:, 11], color=LEFT, label="góc thật $q$")
    ax[1].set(ylabel="gối trái [rad]")
    ax[1].legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
    ax[2].plot(t, log[:, 14], color=LEFT)
    ax[2].axhline(0, color=INK, lw=.6)
    ax[2].set(ylabel="mô-men gối [Nm]", xlabel="thời gian [s]", xlim=(0, t[-1]))
    fig.savefig(OUT / "gait.pdf")
    strikes = t[1:][(log[1:, 1] > 20) & (log[:-1, 1] <= 20)]
    strikes = strikes[np.r_[True, np.diff(strikes) > 0.3]]
    both = np.mean((log[:, 1] > 20) & (log[:, 2] > 20))
    print(f"khối lượng {weight / 9.81:.1f} kg, chu kỳ bước {np.diff(strikes).mean():.2f} s, hai chân cùng chạm {both:.0%}, "
          f"mô-men gối max {abs(log[:, 14]).max():.0f} Nm, sai lệch bám gối TB {abs(log[:, 13] - log[:, 11]).mean():.3f} rad, "
          f"vx TB {log[:, 8].mean():.2f}")


def balance_figure(log):
    t = log[:, 0] - log[0, 0]
    height = log[:, 7].mean()
    omega = np.sqrt(9.81 / height)
    cop = np.convolve(log[:, 4], np.ones(10) / 10, "same")
    fig, ax = plt.subplots(figsize=(6.3, 3), constrained_layout=True)
    ax.plot(t, log[:, 15], color=LEFT, lw=.8, ls=":", label="chân trái")
    ax.plot(t, log[:, 16], color=RIGHT, lw=.8, ls=":", label="chân phải")
    ax.plot(t, cop, color="#8a8a8a", lw=1, label="CoP")
    ax.plot(t, log[:, 6], color=INK, lw=1.8, label="CoM")
    ax.plot(t, log[:, 6] + log[:, 9] / omega, color="#2a9d5c", lw=1.3, label=r"Capture Point $\xi$")
    ax.set(xlabel="thời gian [s]", ylabel="vị trí ngang y [m]", xlim=(0.02, t[-1] - 0.02))
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=7.5, columnspacing=1, handlelength=1.5)
    fig.savefig(OUT / "balance.pdf")
    print(f"độ cao trọng tâm {height:.2f} m, omega {omega:.2f} 1/s")


def response_figure():
    """Tốc độ thật so với lệnh đưa thẳng vào policy (không qua phần bù của sim_node)."""
    g = G1(log=lambda text: None, world="empty")
    g.walk.effective_command = lambda: g.walk.command

    def measure(command):
        g.reset()
        g.set_mode(WALK)
        g.walk.command[:] = command
        for _ in range(150):
            g.step()
        x, y, yaw, turned = *g.data.qpos[:2], yaw_of(g.data.qpos[3:7]), 0
        for _ in range(300):
            before = yaw_of(g.data.qpos[3:7])
            g.step()
            turned += (yaw_of(g.data.qpos[3:7]) - before + np.pi) % (2 * np.pi) - np.pi
        return ((g.data.qpos[0] - x) * np.cos(yaw) + (g.data.qpos[1] - y) * np.sin(yaw)) / 6, turned / 6

    vx = np.round(np.arange(-.5, 1.01, .1), 2)
    wz = np.round(np.arange(-.8, .81, .2), 2)
    real_v = [measure((v, 0, 0))[0] for v in vx]
    stand, moving = [measure((0, 0, w))[1] for w in wz], [measure((.5, 0, w))[1] for w in wz]
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.9), constrained_layout=True)
    ax[0].plot(vx, vx, color=INK, ls=":", lw=1, label="lý tưởng")
    ax[0].plot(vx, real_v, "o-", ms=3.5, color=LEFT, label="đo được")
    ax[0].set(xlabel="lệnh $v_x$ [m/s]", ylabel="tốc độ thật [m/s]", title="Đi thẳng")
    ax[1].plot(wz, wz, color=INK, ls=":", lw=1, label="lý tưởng")
    ax[1].plot(wz, moving, "o-", ms=3.5, color=LEFT, label="đang đi 0.5 m/s")
    ax[1].plot(wz, stand, "s-", ms=3.5, color=RIGHT, label="đứng tại chỗ")
    ax[1].axvspan(-.2, .2, color="#bbbbbb", alpha=.3, lw=0)
    ax[1].set(xlabel=r"lệnh $\omega_z$ [rad/s]", ylabel="tốc độ quay thật [rad/s]", title="Rẽ")
    for a in ax:
        a.legend(fontsize=8)
    fig.savefig(OUT / "response.pdf")
    print("vx", dict(zip(vx.tolist(), np.round(real_v, 2).tolist())))
    print("wz khi đi", dict(zip(wz.tolist(), np.round(moving, 2).tolist())), "tại chỗ", np.round(stand, 2).tolist())


def dance_figure():
    g = G1(log=lambda text: None, world="empty")
    g.set_mode(DANCE)
    policy, rows = g.policies[DANCE], []
    for _ in range(600):
        t = policy.t
        g.step()
        rows.append([t - policy.start, policy.sample(t)[1][KNEE], g.state()[2][KNEE],
                     policy.sample(t)[1][18], g.state()[2][18]])
    rows = np.array(rows)
    fig, ax = plt.subplots(2, 1, figsize=(6.3, 3.4), sharex=True, constrained_layout=True)
    for a, i, name in ((ax[0], 1, "gối trái"), (ax[1], 3, "khuỷu trái")):
        a.plot(rows[:, 0], rows[:, i], color=INK, ls="--", lw=1, label="reference motion")
        a.plot(rows[:, 0], rows[:, i + 1], color=LEFT, label="robot")
        a.set(ylabel=f"{name} [rad]", xlim=(0, 12))
    ax[0].legend(ncol=2, loc="lower center", bbox_to_anchor=(.5, 1))
    ax[1].set(xlabel="thời gian [s]")
    fig.savefig(OUT / "dance.pdf")
    print("sai lệch TB gối, khuỷu", abs(rows[:, 1] - rows[:, 2]).mean().round(3), abs(rows[:, 3] - rows[:, 4]).mean().round(3))


OUT.mkdir(exist_ok=True)
robot, data = walk()
gait_figure(robot, data)
balance_figure(data)
response_figure()
dance_figure()
