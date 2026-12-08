"""Robot mô phỏng: chuyển mode, đứng dậy khi ngã, phối hợp động tác tay với policy chân."""
import mujoco
import numpy as np
import yaml

from .gestures import ARMS, ARMS_DEFAULT, Gesture
from .model import CONTROL_DT, EXTRA_JOINTS, POLICY_DIR, StandPose, load_model
from .policies import DancePolicy, GetUpPolicy, WalkPolicy, gravity_in_body

LIMP, DAMP, STAND, WALK, DANCE, GANGNAM, GETUP = range(1, 8)  # GETUP không có phím riêng
NAMES = {LIMP: "Zero torque", DAMP: "Damping", STAND: "Stand", WALK: "Walk",
         DANCE: "Dance 102", GANGNAM: "Gangnam Style",
         GETUP: "Getting up"}
ROBOT_DOF = 6 + 29  # robot đứng đầu qvel, sau đó là đồ vật di chuyển được, nếu có
# Các mức tốc độ khi lái bằng phím: vx, vy [m/s], yaw [rad/s]
SPEEDS = ((-.5, -.4, -.3, 0, .3, .4, .5, .6, .7, .8, .9, 1.0), (-.3, 0, .3), (-.8, -.4, 0, .4, .8))
LEAN = 2.1  # rad ngả người cho mỗi mét lệch trọng tâm


class G1:
    def __init__(self, log=print, world="rooms"):
        self.log = log
        self.model = m = load_model(world)
        self.data = mujoco.MjData(m)
        self.scratch = mujoco.MjData(m)  # để tính trọng tâm, không chạy vật lý
        self.pose = StandPose(m)
        self.pelvis = m.body("pelvis").id
        # Để MuJoCo tự tính PD trong từng bước vật lý: ctrl = góc đích, lực giới hạn như motor gốc
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.actuator_biastype[:] = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_forcerange[:] = m.actuator_ctrlrange
        m.actuator_forcelimited[:] = 1
        m.actuator_ctrllimited[:] = 0
        self.substeps = round(CONTROL_DT / m.opt.timestep)

        unitree = POLICY_DIR / "unitree"
        fsm = yaml.safe_load((unitree / "fsm.yaml").read_text())["FSM"]
        self.damp_kd = np.array(fsm["Passive"]["kd"], dtype=float)
        self.walk = WalkPolicy(unitree / "velocity")
        self.getup = GetUpPolicy(POLICY_DIR / "getup_v8")
        self.policies = {
            STAND: self.walk, WALK: self.walk, GETUP: self.getup,
            DANCE: DancePolicy(unitree / "dance_102", fsm["Mimic_Dance_102"]),
            GANGNAM: DancePolicy(unitree / "gangnam_style", fsm["Mimic_Gangnam_Style"])}
        self.reset()

    def state(self):
        d = self.data
        return d.qpos[3:7].copy(), d.qvel[3:6].copy(), d.qpos[self.pose.qadr], d.qvel[self.pose.vadr]

    def fallen(self, max_tilt=1.0, min_height=0.45):
        w, x, y, z = self.data.qpos[3:7]
        return 1 - 2 * (x * x + y * y) < np.cos(max_tilt) or self.data.qpos[2] < min_height

    def reset(self):
        """Dựng robot đứng lại ở vị trí ban đầu."""
        self.pose.reset(self.model, self.data)
        self.mode = STAND
        self.after_getup = None
        self.gesture = self.pending_gesture = None
        self.set_mode(STAND)

    def speed(self):
        """Vận tốc lớn nhất trong các bậc tự do của robot."""
        return np.abs(self.data.qvel[:ROBOT_DOF]).max()

    def steady(self):
        """Đã đứng thẳng và gần như đứng yên."""
        return not self.fallen(0.25, 0.68) and self.speed() < 1.0

    def lie_still(self):
        """Hãm khớp chờ nằm yên, đồng thời đưa EXTRA_JOINTS về 0 trước khi khóa."""
        self.mode, self.still_time, self.mode_time = DAMP, 0.0, 0.0
        self.data.eq_active[:] = 0
        kp, kd = np.zeros(29), self.damp_kd.copy()
        kp[EXTRA_JOINTS] = self.getup.kp[EXTRA_JOINTS]
        self.set_gains(kp, kd)

    def update_getup(self):
        """Chờ nằm yên -> policy đứng dậy (kẹt thì đổi bên, thử lại) -> mode người dùng chọn."""
        if self.after_getup is None:
            return
        speed = self.speed()
        self.mode_time += CONTROL_DT
        if self.mode == DAMP:
            self.still_time = self.still_time + CONTROL_DT if speed < 0.5 else 0.0
            if self.still_time >= 0.3 or self.mode_time >= 3:
                self.set_mode(GETUP)
        elif self.steady():
            self.still_time += CONTROL_DT
            if self.still_time >= 0.5:
                self.set_mode(self.after_getup)
        else:
            self.still_time = 0.0
            self.stuck_time = self.stuck_time + CONTROL_DT if speed < 0.5 else 0.0
            if self.stuck_time >= 0.6 or self.mode_time >= 6:
                self.log("Bị kẹt, thử lại bên kia.")
                self.getup.mirror = not self.getup.mirror
                self.lie_still()

    def set_gains(self, kp, kd):
        self.model.actuator_gainprm[:, 0] = kp
        self.model.actuator_biasprm[:, 1] = -np.asarray(kp)
        self.model.actuator_biasprm[:, 2] = -np.asarray(kd)

    def start_gesture(self, name):
        """Làm ngay nếu đang đứng/đi; nếu không thì về Stand (hoặc đứng dậy) trước."""
        if self.mode not in (STAND, WALK):
            self.set_mode(STAND)
        self.pending_gesture = name
        self.calm_time = 0.0

    def arm_com_shift(self, q):
        """Trọng tâm toàn thân lệch bao nhiêu [m, theo hông] so với khi buông tay."""
        com = []
        for arms in (q[ARMS], ARMS_DEFAULT):
            joints = q.copy()
            joints[ARMS] = arms
            self.scratch.qpos[self.pose.qadr] = joints
            mujoco.mj_kinematics(self.model, self.scratch)
            mujoco.mj_comPos(self.model, self.scratch)
            com.append(self.scratch.subtree_com[self.pelvis].copy())
        return com[0] - com[1]

    def update_gesture(self):
        """Trả về góc tay của động tác đang chạy, hoặc None."""
        if self.mode not in (STAND, WALK):
            self.gesture = None
            return None
        if self.pending_gesture is not None:
            # Khi đứng: chờ robot hết chao đảo rồi mới làm
            calm = np.abs(self.data.qvel[:6]).max() < 0.3
            self.calm_time = self.calm_time + CONTROL_DT if calm else 0.0
            if self.gesture or self.mode == WALK or self.calm_time >= 0.3:
                self.gesture = Gesture(self.pending_gesture, self.data.qpos[self.pose.qadr][ARMS])
                self.pending_gesture = None
                kp, kd = self.walk.kp.copy(), self.walk.kd.copy()
                kp[ARMS], kd[ARMS] = 60, 3  # tay nhanh hơn gain đi bộ
                self.set_gains(kp, kd)
                self.log(f"Động tác: {self.gesture.name}")
        if self.gesture and self.gesture.done:
            self.gesture = None
            self.set_gains(self.walk.kp, self.walk.kd)
        return self.gesture.target() if self.gesture else None

    def set_mode(self, mode):
        # Từ thả lỏng/hãm khớp: mới khuỵu xuống một chút cũng coi là ngã, vì không gượng lại kịp
        collapsing = self.mode in (LIMP, DAMP) and self.fallen(max_tilt=0.2, min_height=0.74)
        if STAND <= mode < GETUP and (
                collapsing or self.fallen() or self.mode == GETUP and not self.steady()):
            waiting = self.after_getup is not None
            self.after_getup = mode
            if waiting:
                return  # đang đứng dậy rồi, chỉ đổi mode sẽ chạy sau đó
            self.log(f"Robot đang nằm: chờ nằm yên, tự đứng dậy, rồi sang {NAMES[mode]}.")
            # Đang nghiêng bên trái thì dùng động tác đối xứng
            self.getup.mirror = gravity_in_body(self.data.qpos[3:7])[1] > 0
            self.lie_still()
            return
        elif mode != GETUP:
            self.after_getup = None
        self.still_time = self.mode_time = self.stuck_time = 0.0
        self.data.eq_active[:] = mode == GETUP
        self.mode = mode
        # Ma sát mặc định của MuJoCo để bàn chân trượt dần: đứng yên mà trôi 30 cm mỗi phút.
        # Chỉ chống trượt khi đứng và đi, vì lúc đứng dậy nó làm robot dễ kẹt hơn một chút
        self.model.opt.noslip_iterations = 5 if mode in (STAND, WALK) else 0
        if mode == LIMP:
            self.set_gains(0, 0)
        elif mode == DAMP:
            self.set_gains(0, self.damp_kd)
        else:
            policy = self.policies[mode]
            policy.reset(*self.state())
            self.set_gains(policy.kp, policy.kd)
        self.log(f"Mode: {NAMES[mode]}")

    def move(self, axis, direction):
        """Tăng (+1) hoặc giảm (-1) một mức tốc độ."""
        if self.mode != WALK:
            self.set_mode(WALK)
        if self.mode != WALK:
            return  # còn đang đứng dậy
        now = self.walk.command[axis]
        levels = [v for v in SPEEDS[axis] if (v - now) * direction > 1e-6]
        if levels:
            self.walk.command[axis] = min(levels, key=lambda v: abs(v - now))

    def step(self):
        """Một chu kỳ điều khiển 20 ms."""
        self.update_getup()
        policy = self.policies.get(self.mode)
        if policy and self.mode != GETUP and self.fallen():
            self.log("Robot ngã, chuyển sang hãm khớp.")
            self.set_mode(DAMP)
        elif isinstance(policy, DancePolicy) and policy.done:
            self.set_mode(STAND)
        policy = self.policies.get(self.mode)
        arms = self.update_gesture()
        if policy:
            quat, gyro, q, dq = self.state()
            if arms is not None:
                # Policy chưa học các tư thế tay này: báo là tay đang buông, đồng thời báo
                # hướng thân lệch đi một chút để nó ngả người bù trọng tâm
                shift = self.arm_com_shift(q)
                q[ARMS], dq[ARMS] = ARMS_DEFAULT, 0
                tilt = np.array([1, -LEAN * shift[1] / 2, LEAN * shift[0] / 2, 0])
                mujoco.mju_mulQuat(quat, quat.copy(), tilt / np.linalg.norm(tilt))
            self.data.ctrl[:] = policy.act(quat, gyro, q, dq)
            if arms is not None:
                self.data.ctrl[ARMS] = arms
        else:
            self.data.ctrl[:] = 0
        mujoco.mj_step(self.model, self.data, self.substeps)
