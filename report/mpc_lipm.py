"""MPC tối giản cho LIPM: giữ thăng bằng ngang khi bước tại chỗ. Chỉ là mô hình toán, không chạy G1.

python3 report/mpc_lipm.py --push 0.1
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import lsq_linear

DT, N = 0.02, 60                  # MPC 50 Hz, nhìn trước 1.2 s
OMEGA = np.sqrt(9.81 / 0.71)      # độ cao CoM của G1 trong mô phỏng
STEP, FOOT, HALF = 0.3, 0.115, 0.03  # thời gian mỗi bước [s], chân cách giữa [m], nửa bề rộng bàn chân [m]
W_POS, W_VEL, W_COP = 1.0, 0.1, 10.0  # trọng số: CoM ở giữa, CoM chậm, CoP ở giữa bàn chân

ch, sh = np.cosh(OMEGA * DT), np.sinh(OMEGA * DT)
A = np.array([[ch, sh / OMEGA], [OMEGA * sh, ch]])   # x = [vị trí CoM, vận tốc CoM]
B = np.array([1 - ch, -OMEGA * sh])                  # đầu vào p = CoP

# Dự đoán cả N bước một lúc: X = PX x0 + PU p
PX = np.vstack([np.linalg.matrix_power(A, k + 1) for k in range(N)])
PU = np.zeros((2 * N, N))
for k in range(N):
    for j in range(k + 1):
        PU[2 * k:2 * k + 2, j] = np.linalg.matrix_power(A, k - j) @ B
W = np.sqrt(np.tile([W_POS, W_VEL], N))


def foot(k):
    """Tâm bàn chân đang chống ở chu kỳ k: trái (+) rồi phải (-)."""
    return FOOT if int((k + 0.5) * DT / STEP) % 2 == 0 else -FOOT


def mpc(x, k):
    """Giải QP: tìm N giá trị CoP nằm trong bàn chân, trả về giá trị đầu tiên."""
    center = np.array([foot(k + i) for i in range(N)])
    H = np.vstack([W[:, None] * PU, np.sqrt(W_COP) * np.eye(N)])
    b = np.concatenate([-W * (PX @ x), np.sqrt(W_COP) * center])
    return lsq_linear(H, b, (center - HALF, center + HALF)).x[0]


def run(push, steps=180, push_at=95):
    x, rows = np.array([0.0, FOOT * OMEGA * np.tanh(OMEGA * STEP / 2)]), []
    for k in range(steps):
        if k == push_at:
            x[1] += push
        p = mpc(x, k)
        rows.append([k * DT, x[0], x[0] + x[1] / OMEGA, p, foot(k)])
        x = A @ x + B * p
        if abs(x[0]) > 0.5:
            break
    return np.array(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", type=float, default=0.1, help="cú đẩy ngang [m/s] ở giây 1.9")
    push = parser.parse_args().push
    r = run(push)
    print("NGÃ" if len(r) < 180 else "Giữ được thăng bằng", f"với cú đẩy {push} m/s")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(6.3, 3), constrained_layout=True)
    ax.fill_between(r[:, 0], r[:, 4] - HALF, r[:, 4] + HALF, step="post", color="#1f6fb4", alpha=.18, lw=0,
                    label="bàn chân đang chống")
    ax.step(r[:, 0], r[:, 3], where="post", color="#8a8a8a", lw=1.2, label="CoP do MPC chọn")
    ax.plot(r[:, 0], r[:, 1], color="#333333", lw=1.8, label="CoM")
    ax.plot(r[:, 0], r[:, 2], color="#2a9d5c", lw=1.3, label=r"Capture Point $\xi$")
    if push:
        ax.axvline(95 * DT, color="#d1622b", ls="--", lw=1, label=f"đẩy {push} m/s")
    ax.set(xlabel="thời gian [s]", ylabel="vị trí ngang y [m]", xlim=(0, r[-1, 0]))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=5, loc="lower center", bbox_to_anchor=(.5, 1), fontsize=7.5, frameon=False, columnspacing=1, handlelength=1.4)
    out = Path(__file__).resolve().parent / "figures/mpc.pdf"
    fig.savefig(out)
    print("Hình:", out)
