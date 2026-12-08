"""Camera đầu của G1: render ảnh từ MuJoCo (khoảng 10 ms mỗi ảnh) và phát lên ROS2."""
from array import array

import mujoco
import numpy as np
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image

from .model import CAMERA, CAMERA_FOVY
from .sensor_thread import SensorThread

FRAME = "d435_optical_frame"


class HeadCamera(SensorThread):
    def __init__(self, node, model, width, height):
        self.model, self.width, self.height = model, width, height
        self.data = mujoco.MjData(model)  # bản chụp trạng thái cho luồng render
        self.image_pub = node.create_publisher(Image, "camera/image_raw", qos_profile_sensor_data)
        self.info_pub = node.create_publisher(CameraInfo, "camera/camera_info", qos_profile_sensor_data)

        focal = height / 2 / np.tan(np.radians(CAMERA_FOVY) / 2)
        cx, cy = width / 2, height / 2
        self.info = CameraInfo(width=width, height=height, distortion_model="plumb_bob", d=[0.0] * 5,
                               k=[focal, 0.0, cx, 0.0, focal, cy, 0.0, 0.0, 1.0],
                               r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                               p=[focal, 0.0, cx, 0.0, 0.0, focal, cy, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.info.header.frame_id = FRAME

        self.renderer = None
        self.log = node.get_logger()
        super().__init__()

    def publish(self, data, stamp):
        """Gọi từ vòng điều khiển. Ảnh trước chưa xong hoặc không ai xem thì bỏ qua ảnh này."""
        if self.closing or self.busy():
            return
        self.info.header.stamp = stamp
        if self.image_pub.get_subscription_count() == 0:
            self.info_pub.publish(self.info)
            return
        mujoco.mj_copyData(self.data, self.model, data)
        self.start_frame()

    def run(self):
        # Ngữ cảnh OpenGL gắn với luồng tạo ra nó, nên tạo, dùng và đóng renderer đều ở đây
        try:
            self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        except Exception as error:  # card đồ họa hoặc driver có vấn đề: vẫn mô phỏng, chỉ thiếu camera
            self.log.error(f"Camera không chạy được: {error}")
            self.closing = True
            return
        with self.renderer:
            super().run()

    def produce(self):
        self.renderer.update_scene(self.data, CAMERA)
        pixels = self.renderer.render()
        self.info_pub.publish(self.info)
        self.image_pub.publish(Image(
            header=self.info.header, height=self.height, width=self.width, encoding="rgb8",
            step=self.width * 3, data=array("B", pixels.tobytes())))
