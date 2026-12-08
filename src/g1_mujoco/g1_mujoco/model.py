"""Nạp model G1 29 DoF và tư thế đứng ban đầu."""
from pathlib import Path

import mujoco
import numpy as np
from ament_index_python.packages import get_package_share_directory

MJCF_DIR = Path(get_package_share_directory("g1_description")) / "mjcf"
WORLDS = {"rooms": "scene_rooms.xml", "empty": "scene_29dof.xml"}  # căn nhà nhiều phòng / chỉ có sàn
POLICY_DIR = Path(get_package_share_directory("g1_mujoco")) / "policies"
CONTROL_DT = 0.02  # policy chạy 50 Hz
EXTRA_JOINTS = [13, 14, 20, 21, 27, 28]  # motor bản 23 DoF không có: eo roll/pitch, cổ tay pitch/yaw


# Camera RealSense D435 ở đầu: vị trí và góc chúi trên torso_link theo URDF (d435_joint)
CAMERA = "d435"
CAMERA_POS = (0.0576235, 0.01753, 0.41987)
CAMERA_PITCH = 0.8307767
CAMERA_FOVY = 42.0  # góc nhìn dọc của ảnh màu D435 [độ]


def load_model(world="rooms"):
    """Model 29 DoF của Unitree, thêm camera đầu và hai thứ để robot chống tay đứng dậy được:

    - Va chạm bàn tay: trong file gốc bàn tay chỉ để hiển thị nên xuyên qua sàn.
    - Khóa EXTRA_JOINTS (chỉ bật khi đứng dậy), giống bản 23 DoF mà policy đã học.
      Motor cổ tay thật chỉ 5 Nm nên robot 29 DoF thật KHÔNG làm được như vậy.

    world: một trong WORLDS.
    """
    spec = mujoco.MjSpec.from_file(str(MJCF_DIR / WORLDS[world]))
    for geom in spec.geoms:
        if geom.meshname.endswith("rubber_hand"):
            geom.contype = geom.conaffinity = 1
    for i in EXTRA_JOINTS:
        spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
                          name1=spec.actuators[i].target, data=np.zeros(11), active=False)
    # Camera MuJoCo nhìn theo -z, trục x sang phải, y lên trên
    sin, cos = np.sin(CAMERA_PITCH), np.cos(CAMERA_PITCH)
    camera = spec.body("torso_link").add_camera(name=CAMERA, pos=CAMERA_POS, fovy=CAMERA_FOVY)
    camera.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
    camera.alt.xyaxes = [0, -1, 0, sin, 0, cos]
    return spec.compile()


class StandPose:
    """Địa chỉ 29 khớp (theo thứ tự motor) và cách đặt robot đứng trên sàn."""
    LEG = [-.1, 0, 0, .3, -.18, 0]  # hông pitch, roll, yaw, gối, cổ chân pitch, roll [rad]
    ARM = [0, 0, 0, .6, 0, 0, 0]

    def __init__(self, model):
        joints = model.actuator_trnid[:, 0]
        self.names = [model.joint(j).name for j in joints]
        self.qadr = model.jnt_qposadr[joints]
        self.vadr = model.jnt_dofadr[joints]
        self.target = np.array(self.LEG * 2 + [0] * 3 + self.ARM * 2, dtype=float)

    def reset(self, model, data):
        """Đặt robot vào tư thế đứng, bàn chân vừa chạm sàn."""
        mujoco.mj_resetData(model, data)
        data.qpos[self.qadr] = self.target
        mujoco.mj_forward(model, data)
        # Các điểm tiếp xúc của bàn chân là những hình cầu nhỏ
        in_robot = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
        spheres = in_robot & (model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
        data.qpos[2] -= np.min(data.geom_xpos[spheres, 2] - model.geom_size[spheres, 0])
        mujoco.mj_forward(model, data)
