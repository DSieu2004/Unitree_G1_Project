"""LiDAR Livox Mid-360 trên đầu G1: quét tia trong MuJoCo, phát point cloud và lát cắt 2D /scan.

Khác máy thật: cả khung hình quét cùng một thời điểm (không méo khi robot di chuyển), không thấy
thân robot, không có cường độ phản xạ.
"""
import copy
from array import array

import mujoco
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, PointCloud2, PointField

from .odometry import yaw_of
from .sensor_thread import SensorThread

FRAME = "mid360_link"
POSITION = (0.0002835, 0.00003, 0.40618)  # trên torso_link, theo URDF (mid360_joint)
PITCH = 0.04014257
# Mid-360 nhìn từ -7 đến 52 độ, nhưng G1 gắn ngược đầu nên thành -52 đến 7 độ
ELEVATION = np.radians((-52, 7))
RANGE = (0.1, 40.0)      # [m]
NOISE = 0.02             # độ lệch chuẩn của khoảng cách [m]
POINTS_PER_SECOND = 200_000
SCAN_HEIGHT = (0.2, 1.8)  # /scan gộp mọi vật trong khoảng độ cao này [m]
SCAN_BEAMS = 720
ROBOT_GROUP = 5          # nhóm hình riêng để tia bỏ qua thân robot


class Mid360:
    """Phần quét tia, không cần ROS2."""

    def __init__(self, model, rays):
        self.model = copy.copy(model)
        in_robot = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
        self.model.geom_group[in_robot] = ROBOT_GROUP
        self.groups = np.ones(mujoco.mjNGROUP, dtype=np.uint8)
        self.groups[ROBOT_GROUP] = 0
        self.data = mujoco.MjData(self.model)
        self.torso = model.body("torso_link").id
        sin, cos = np.sin(PITCH), np.cos(PITCH)
        self.mount = np.array([[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]])
        self.rays = rays
        self.count = 0
        self.random = np.random.default_rng(0)

    def directions(self):
        """Các tia rải đều và không lặp lại giữa các khung hình, như kiểu quét của Livox."""
        n = self.count + np.arange(self.rays)
        self.count = (self.count + self.rays) % 100_000_000
        azimuth = 2 * np.pi * (n * 0.7548776662466927 % 1)
        elevation = ELEVATION[0] + (ELEVATION[1] - ELEVATION[0]) * (n * 0.5698402909980532 % 1)
        flat = np.cos(elevation)
        return np.stack([flat * np.cos(azimuth), flat * np.sin(azimuth), np.sin(elevation)], axis=1)

    def scan(self, qpos):
        """Các điểm đo được [N, 3] trong hệ trục FRAME."""
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        torso = self.data.xmat[self.torso].reshape(3, 3)
        origin = self.data.xpos[self.torso] + torso @ POSITION
        rays = self.directions()
        distance, geom = np.empty(self.rays), np.empty(self.rays, dtype=np.int32)
        mujoco.mj_multiRay(self.model, self.data, origin, (rays @ (torso @ self.mount).T).ravel(),
                           self.groups, True, -1, geom, distance, None, self.rays, RANGE[1])
        hit = (geom >= 0) & (distance >= RANGE[0]) & (distance <= RANGE[1])
        distance = distance[hit] + self.random.normal(0, NOISE, np.count_nonzero(hit))
        return (rays[hit] * distance[:, None]).astype(np.float32)

    def footprint_points(self, points):
        """Đổi điểm của lần scan() vừa rồi sang base_footprint: dưới hông, trên sàn, trục z thẳng đứng."""
        torso = self.data.xmat[self.torso].reshape(3, 3)
        world = (points @ self.mount.T + POSITION) @ torso.T + self.data.xpos[self.torso]
        world[:, :2] -= self.data.qpos[:2]
        yaw = yaw_of(self.data.qpos[3:7])
        cos, sin = np.cos(yaw), np.sin(yaw)
        return world @ np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]])


def flat_scan(points):
    """Khoảng cách tới vật gần nhất theo SCAN_BEAMS hướng, bắt đầu từ -pi; inf: không thấy gì."""
    points = points[(points[:, 2] > SCAN_HEIGHT[0]) & (points[:, 2] < SCAN_HEIGHT[1])]
    distance = np.hypot(points[:, 0], points[:, 1])
    angle = np.arctan2(points[:, 1], points[:, 0])
    beam = np.round((angle + np.pi) / (2 * np.pi) * SCAN_BEAMS).astype(int) % SCAN_BEAMS
    nearest = np.full(SCAN_BEAMS, np.inf)
    np.minimum.at(nearest, beam, distance)
    # Trung bình các điểm sát điểm gần nhất, để nhiễu không kéo tường lại gần
    same = distance < nearest[beam] + 4 * NOISE
    count = np.bincount(beam[same], minlength=SCAN_BEAMS)
    total = np.bincount(beam[same], distance[same], minlength=SCAN_BEAMS)
    return np.where(count > 0, total / np.maximum(count, 1), np.inf).astype(np.float32)


class HeadLidar(SensorThread):
    def __init__(self, node, model, rate):
        self.lidar = Mid360(model, round(POINTS_PER_SECOND / rate))
        self.pub = node.create_publisher(PointCloud2, "livox/lidar", qos_profile_sensor_data)
        self.cloud = PointCloud2(height=1, point_step=12, is_dense=True, fields=[
            PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
            for i, name in enumerate("xyz")])
        self.cloud.header.frame_id = FRAME
        self.scan_pub = node.create_publisher(LaserScan, "scan", qos_profile_sensor_data)
        step = 2 * np.pi / SCAN_BEAMS
        self.flat = LaserScan(angle_min=-np.pi, angle_max=np.pi - step, angle_increment=step,
                              scan_time=1 / rate, range_min=RANGE[0], range_max=RANGE[1])
        self.flat.header.frame_id = "base_footprint"
        super().__init__()

    def publish(self, data, stamp):
        """Gọi từ vòng điều khiển. Lần quét trước chưa xong hoặc không ai xem thì bỏ qua."""
        if self.busy() or self.pub.get_subscription_count() + self.scan_pub.get_subscription_count() == 0:
            return
        self.qpos = data.qpos.copy()
        self.cloud.header.stamp = self.flat.header.stamp = stamp
        self.start_frame()

    def produce(self):
        points = self.lidar.scan(self.qpos)
        self.cloud.width = len(points)
        self.cloud.row_step = points.nbytes
        self.cloud.data = array("B", points.tobytes())
        self.pub.publish(self.cloud)
        self.flat.ranges = array("f", flat_scan(self.lidar.footprint_points(points)).tobytes())
        self.scan_pub.publish(self.flat)
