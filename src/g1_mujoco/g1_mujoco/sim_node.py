"""Node ROS2 chạy mô phỏng G1 và cửa sổ MuJoCo.

Phím (bấm vào cửa sổ MuJoCo, hàng số hoặc numpad):
    1 thả lỏng   2 hãm khớp   3 đứng   4 đi tới   5 Dance 102   6 Gangnam Style
    Động tác tay: 7 8 9 ; ' /   có 3 trang, phím \\ để đổi trang
    Mũi tên lên/xuống: đi tới/lùi     trái/phải: rẽ     , và . : đi ngang
    0: dừng bước     Backspace: đặt robot về tư thế đứng ban đầu
    Robot đang nằm mà nhấn 3-6 hoặc một động tác tay: tự đứng dậy rồi mới làm.
"""
import os
import time
from collections import deque

# Render ảnh camera bằng EGL, tách khỏi cửa sổ MuJoCo. Phải đặt trước khi import mujoco.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import mujoco.viewer
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy._rclpy_pybind11 import RCLError
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from .camera import HeadCamera
from .gestures import GESTURE_KEYS, GESTURES, PAGES
from .lidar import HeadLidar
from .model import CONTROL_DT
from .odometry import Odometry2D, yaw_of
from .robot import DAMP, DANCE, G1, GANGNAM, LIMP, NAMES, STAND, WALK

MODES = {"limp": LIMP, "damp": DAMP, "stand": STAND, "walk": WALK, "dance": DANCE, "gangnam": GANGNAM}
GESTURE_IDS = {name.lower().replace(" ", "_").replace("-", "_"): name for name in GESTURES}
MOVES = {265: (0, 1), 264: (0, -1),   # lên / xuống
         263: (2, 1), 262: (2, -1),   # trái / phải
         44: (1, 1), 46: (1, -1)}     # , / .


# Các hiển thị MuJoCo có phím tắt trùng với phím điều khiển robot ( , ' ; \\ / )
OUR_KEYS = set(GESTURE_KEYS + "\\,.")
VIS_FLAGS = [i for i, (_, _, key) in enumerate(mujoco.mjVISSTRING) if key in OUR_KEYS]
RENDER_FLAGS = [i for i, (_, _, key) in enumerate(mujoco.mjRNDSTRING) if key in OUR_KEYS]


def yaw_quat(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


class SimNode(Node):
    def __init__(self):
        super().__init__("g1_sim")
        self.headless = self.declare_parameter("headless", False).value
        self.cmd_timeout = self.declare_parameter("cmd_vel_timeout", 1.0).value
        rate = self.declare_parameter("publish_rate", 50.0).value
        self.publish_every = max(1, round(1 / (rate * CONTROL_DT)))
        camera_rate = self.declare_parameter("camera_rate", 25.0).value
        width = self.declare_parameter("camera_width", 640).value
        height = self.declare_parameter("camera_height", 360).value
        self.steps = 0
        self.page = 0         # trang động tác tay
        self.last_cmd = None  # lúc nhận /cmd_vel gần nhất; None: đang lái bằng phím
        self.start_walking = False  # vừa nhấn phím 4: đi tới ngay khi vào mode Walk
        self.skipped = 0  # số khung hình cửa sổ vừa bỏ liên tiếp
        self.g1 = G1(log=self.get_logger().info, world=self.declare_parameter("world", "rooms").value)

        self.camera = HeadCamera(self, self.g1.model, width, height) if camera_rate > 0 else None
        self.camera_every = max(1, round(1 / (camera_rate * CONTROL_DT))) if camera_rate > 0 else 0
        lidar_rate = self.declare_parameter("lidar_rate", 10.0).value
        self.lidar = HeadLidar(self, self.g1.model, lidar_rate) if lidar_rate > 0 else None
        self.lidar_every = max(1, round(1 / (lidar_rate * CONTROL_DT))) if lidar_rate > 0 else 0
        self.joint_pub = self.create_publisher(JointState, "joint_states", 10)
        self.odom_pub = self.create_publisher(Odometry, "odom", 10)
        self.truth_pub = self.create_publisher(Odometry, "ground_truth", 10)
        self.odometry = Odometry2D((0, 0, 0), self.declare_parameter("odom_drift", 1.0).value)
        self.imu_pub = self.create_publisher(Imu, "imu", 10)
        self.status_pub = self.create_publisher(String, "g1/status", 10)
        self.tf = TransformBroadcaster(self)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(String, "g1/mode", self.on_mode, 10)
        self.create_subscription(String, "g1/gesture", self.on_gesture, 10)

    # ---- Lệnh từ ROS2 ----
    def on_cmd_vel(self, msg):
        """Chỉ nhận khi robot đang đứng hoặc đi; tốc độ bị giới hạn theo policy."""
        command = [msg.linear.x, msg.linear.y, msg.angular.z / self.g1.walk.TURN_RESPONSE]
        if self.g1.mode == STAND and any(command):
            self.set_mode(WALK)
        if self.g1.mode == WALK:
            self.g1.walk.command[:] = command
            self.g1.walk.command.clip(*self.g1.walk.limits.T, out=self.g1.walk.command)
            self.last_cmd = time.monotonic()

    def on_mode(self, msg):
        if msg.data == "reset":
            self.g1.reset()
        elif msg.data in MODES:
            self.set_mode(MODES[msg.data])
        else:
            self.get_logger().warning(f"Không có mode '{msg.data}'. Dùng: reset, {', '.join(MODES)}")

    def on_gesture(self, msg):
        if msg.data in GESTURE_IDS:
            self.g1.start_gesture(GESTURE_IDS[msg.data])
        else:
            self.get_logger().warning(f"Không có động tác '{msg.data}'. Dùng: {', '.join(GESTURE_IDS)}")

    def set_mode(self, mode):
        self.g1.pending_gesture = None
        self.last_cmd = None
        self.start_walking = False
        self.g1.set_mode(mode)

    # ---- Phím từ cửa sổ MuJoCo ----
    def on_key(self, key):
        if 320 <= key <= 329:  # numpad -> hàng số
            key -= 272
        char = chr(key) if 0 < key < 128 else ""
        if char == str(WALK) and self.g1.mode == WALK:  # đang đi thì đi tiếp, đang dừng thì đi lại
            self.last_cmd = None
            self.start_walking = not self.g1.walk.command.any()
        elif char and char in "123456":
            self.set_mode(int(char))
            self.start_walking = int(char) == WALK
        elif char == "0":
            self.g1.walk.command[:] = 0
            self.start_walking = False
        elif char == "\\":
            self.page = (self.page + 1) % len(PAGES)
        elif char and char in GESTURE_KEYS:
            slot = GESTURE_KEYS.index(char)
            if slot < len(PAGES[self.page]):
                self.g1.start_gesture(PAGES[self.page][slot])
        elif key in MOVES:
            self.last_cmd = None
            self.g1.move(*MOVES[key])

    # ---- Vòng lặp ----
    def step(self):
        """Một chu kỳ 20 ms."""
        if self.last_cmd and time.monotonic() - self.last_cmd > self.cmd_timeout:
            self.g1.walk.command[:] = 0
            self.last_cmd = None
        if self.start_walking and self.g1.mode == WALK:  # có thể phải đứng dậy xong mới tới đây
            self.start_walking = False
            self.g1.move(0, 1)
        self.g1.step()
        self.steps += 1
        stamp = self.get_clock().now().to_msg()
        if self.steps % self.publish_every == 0:
            self.publish(stamp)
        if self.camera and self.steps % self.camera_every == 0:
            self.camera.publish(self.g1.data, stamp)
        if self.lidar and self.steps % self.lidar_every == 0:
            self.lidar.publish(self.g1.data, stamp)

    def publish(self, stamp):
        quat, gyro, q, dq = self.g1.state()
        data = self.g1.data

        joints = JointState(name=self.g1.pose.names, position=q.tolist(), velocity=dq.tolist(),
                            effort=data.actuator_force.tolist())
        joints.header.stamp = stamp
        self.joint_pub.publish(joints)

        # base_footprint: hình chiếu của hông xuống sàn, chỉ xoay quanh trục đứng
        true_pose = (data.qpos[0], data.qpos[1], yaw_of(quat))
        x, y, yaw = self.odometry.update(true_pose)
        tilt = self.turned(quat, -true_pose[2])  # phần nghiêng còn lại của hông
        height = data.qpos[2]
        self.tf.sendTransform([self.transform(stamp, "odom", "base_footprint", (x, y, 0.0), yaw_quat(yaw)),
                               self.transform(stamp, "base_footprint", "pelvis", (0.0, 0.0, height), tilt)])

        # Odometry quy ước vận tốc theo child_frame_id; MuJoCo cho vận tốc thẳng theo hệ thế giới
        velocity = (self.to_body(quat, data.qvel[:3]), gyro.tolist())
        odom = self.odometry_msg(stamp, "odom", (x, y, height), self.turned(quat, yaw - true_pose[2]), velocity)
        self.odom_pub.publish(odom)
        truth = self.odometry_msg(stamp, "world", data.qpos[:3], quat, velocity)
        self.truth_pub.publish(truth)

        imu = Imu(orientation=truth.pose.pose.orientation, angular_velocity=truth.twist.twist.angular)
        imu.header.stamp, imu.header.frame_id = stamp, "pelvis"
        accel = data.sensor("imu_acc").data
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = accel.tolist()
        self.imu_pub.publish(imu)

        self.status_pub.publish(String(data=self.status()))

    @staticmethod
    def transform(stamp, parent, child, position, quat):
        msg = TransformStamped(child_frame_id=child)
        msg.header.stamp, msg.header.frame_id = stamp, parent
        move, rotation = msg.transform.translation, msg.transform.rotation
        move.x, move.y, move.z = map(float, position)
        rotation.w, rotation.x, rotation.y, rotation.z = map(float, quat)
        return msg

    @staticmethod
    def odometry_msg(stamp, frame, position, quat, velocity):
        msg = Odometry(child_frame_id="pelvis")
        msg.header.stamp, msg.header.frame_id = stamp, frame
        place, rotation, twist = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        place.x, place.y, place.z = map(float, position)
        rotation.w, rotation.x, rotation.y, rotation.z = map(float, quat)
        twist.linear.x, twist.linear.y, twist.linear.z = velocity[0]
        twist.angular.x, twist.angular.y, twist.angular.z = velocity[1]
        return msg

    @staticmethod
    def turned(quat, yaw):
        """Xoay thêm một góc quanh trục đứng."""
        result = quat.copy()
        mujoco.mju_mulQuat(result, yaw_quat(yaw), quat)
        return result

    @staticmethod
    def to_body(quat, vector):
        inverse, result = quat.copy(), vector.copy()
        mujoco.mju_negQuat(inverse, quat)
        mujoco.mju_rotVecQuat(result, vector.copy(), inverse)
        return result.tolist()

    def status(self):
        gesture = self.g1.gesture
        return NAMES[self.g1.mode] + (f" + {gesture.name}" if gesture else "")

    def hud(self):
        text = self.status()
        if self.g1.mode == WALK:
            text += "\nvx {:+.1f}  vy {:+.1f} m/s  yaw {:+.1f} rad/s".format(*self.g1.walk.command)
        arms = "  ".join(f"{k} {name}" for k, name in zip(GESTURE_KEYS, PAGES[self.page]))
        return (f"{text}\n1 Limp  2 Damp  3 Stand  4 Walk  5 Dance  6 Gangnam\n"
                f"Arms {self.page + 1}/{len(PAGES)} (\\ next page):  {arms}\n"
                "Arrows: walk/turn   , . : sidestep   0: stop   Backspace: reset")

    def run(self):
        if self.headless:
            self.loop(lambda: rclpy.ok(), self.step)
            return
        print(__doc__)
        keys = deque()  # phím đến từ luồng của viewer, xử lý trong vòng lặp chính
        with mujoco.viewer.launch_passive(self.g1.model, self.g1.data, key_callback=keys.append) as viewer:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = self.g1.model.body("pelvis").id
            viewer.cam.distance, viewer.cam.elevation, viewer.cam.azimuth = 6.0, -50, 30  # nhìn qua khỏi tường
            groups = viewer.opt.geomgroup.copy()
            vis_flags = viewer.opt.flags[VIS_FLAGS]
            render_flags = [int(mujoco.mjRNDSTRING[i][1]) for i in RENDER_FLAGS]

            def tick():
                with viewer.lock():
                    if self.g1.data.time == 0:  # vừa nhấn Backspace
                        self.start_walking = False
                        self.g1.reset()
                    while keys:
                        self.on_key(keys.popleft())
                    self.step()
                    # Phím điều khiển robot cũng là phím tắt hiển thị của MuJoCo (0-5: nhóm
                    # hình, còn lại: xem VIS_FLAGS), nên trả hiển thị về như cũ
                    viewer.opt.geomgroup[:] = groups
                    viewer.opt.flags[VIS_FLAGS] = vis_flags
                    viewer.user_scn.flags[RENDER_FLAGS] = render_flags
                # sync() chờ cửa sổ vẽ xong (card tích hợp: ~20 ms). Đang trễ thì bỏ bớt khung
                # hình để robot vẫn chạy đúng tốc độ thật, nhưng không bỏ quá 4 khung liền
                self.skipped += 1
                if time.monotonic() - self.next_step > CONTROL_DT / 2 and self.skipped < 5:
                    return
                self.skipped = 0
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                                  mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, self.hud(), ""))
                viewer.sync()

            self.loop(lambda: rclpy.ok() and viewer.is_running(), tick)

    def loop(self, running, tick):
        self.next_step = time.monotonic()
        while running():
            rclpy.spin_once(self, timeout_sec=0)
            tick()
            self.next_step = max(self.next_step + CONTROL_DT, time.monotonic() - 0.1)
            time.sleep(max(0, self.next_step - time.monotonic()))


def main():
    rclpy.init()
    node = SimNode()
    try:
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RCLError:
        if rclpy.ok():  # không phải do ROS2 đang tắt giữa lúc publish
            raise
    finally:
        for sensor in (node.camera, node.lidar):
            if sensor:
                sensor.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
