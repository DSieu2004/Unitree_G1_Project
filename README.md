# Unitree G1 – mô phỏng MuJoCo trên ROS2 Humble

```
src/
├── g1_description/      Model G1 29 DoF: MJCF (MuJoCo), URDF (RViz), mesh
└── g1_mujoco/
    ├── g1_mujoco/       sim_node.py  node ROS2, cửa sổ, phím bấm
    │                    robot.py     chuyển mode, đứng dậy, phối hợp tay và chân
    │                    policies.py  chạy các policy ONNX
    │                    gestures.py  15 động tác tay
    │                    camera.py    ảnh từ camera đầu
    │                    lidar.py     point cloud từ LiDAR Mid-360
    │                    odometry.py  odom có sai số tích lũy
    │                    sensor_thread.py  luồng riêng cho camera và LiDAR
    │                    model.py     nạp model, tư thế đứng ban đầu
    ├── policies/        File policy và nguồn gốc (xem README.md trong đó)
    ├── launch/ config/  sim.launch.py, sim.yaml, slam.yaml, nav2.yaml, navigate.xml (xử lý khi kẹt)
    ├── maps/            Bản đồ căn nhà cho Nav2
    └── test/            Kiểm tra tự động, không cần cửa sổ
```

## Cài đặt và build

```bash
pip install --user -r requirements.txt
sudo apt install ros-humble-slam-toolbox ros-humble-navigation2
source /opt/ros/humble/setup.bash
colcon build --symlink-install
```

Sửa code trong `src/` xong thì build lại. Trong VSCode, Ctrl+Shift+B sẽ build rồi chạy mô phỏng.

## Chạy

```bash
source install/setup.bash
ros2 launch g1_mujoco sim.launch.py rviz:=true       # MuJoCo và RViz
ros2 launch g1_mujoco sim.launch.py rviz:=true slam:=true   # thêm SLAM, vẽ bản đồ /map
ros2 launch g1_mujoco sim.launch.py                  # chỉ MuJoCo; headless:=true để không mở cửa sổ
ros2 launch g1_description display.launch.py         # chỉ RViz, kéo thanh trượt đổi tư thế
```

Bấm vào cửa sổ MuJoCo rồi dùng phím:

| Phím | Chức năng |
|---|---|
| 1 – 6 | thả lỏng, hãm khớp, đứng, đi tới, Dance 102, Gangnam Style |
| 7 8 9 ; ' / | động tác tay (3 trang, `\` để đổi trang) |
| Mũi tên, `,` `.` | đi tới/lùi, rẽ, đi ngang; bấm thêm để nhanh hơn, bấm ngược lại để giảm |
| 0 / Backspace | dừng bước / đặt robot về tư thế đứng ban đầu |

## Giao tiếp ROS2

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/camera/image_raw` `/camera/camera_info` | sensor_msgs/Image, CameraInfo | camera D435 ở đầu, 640×360, 25 Hz, frame `d435_optical_frame` |
| `/livox/lidar` | sensor_msgs/PointCloud2 | LiDAR Mid-360 ở đầu, 10 Hz, tối đa 20 000 điểm mỗi lần, nhiễu 2 cm, frame `mid360_link` |
| `/scan` | sensor_msgs/LaserScan | lát cắt 2D từ LiDAR (vật cao 0.2–1.8 m), 720 tia, frame `base_footprint` |
| `/ground_truth` | nav_msgs/Odometry | vị trí thật của robot, để chấm điểm SLAM |
| `/cmd_vel` (nhận) | geometry_msgs/Twist | x −0.5…1.0, y ±0.3 m/s, yaw ±0.5 rad/s; lệnh dưới 0.3 m/s được nâng lên 0.3, chỉ có yaw thì xoay tại chỗ khoảng 0.57 rad/s; chỉ nhận khi đang đứng hoặc đi |
| `/g1/mode` (nhận) | std_msgs/String | `limp damp stand walk dance gangnam reset` |
| `/g1/gesture` (nhận) | std_msgs/String | `high_wave shake_hand clap hands_up hug high_five face_wave two_hand_kiss left_kiss right_kiss heart right_heart right_hand_up reject x_ray` |
| `/joint_states` `/odom` `/imu` `/g1/status` `/tf` | | trạng thái robot, 50 Hz; `/odom` có sai số tích lũy (`odom_drift`); TF `odom` → `base_footprint` → `pelvis` → các khâu |

```bash
ros2 topic pub --once /g1/gesture std_msgs/msg/String "{data: high_wave}"
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

## Vẽ và lưu bản đồ

Chạy với `slam:=true`, lái robot qua các phòng rồi lưu ra `maps/nha.pgm` và `maps/nha.yaml`:

```bash
mkdir -p maps && ros2 run nav2_map_server map_saver_cli -f maps/nha
```

## Tự đi tới đích (Nav2)

```bash
ros2 launch g1_mujoco sim.launch.py rviz:=true nav:=true                       # bản đồ có sẵn
ros2 launch g1_mujoco sim.launch.py rviz:=true nav:=true map:=$PWD/maps/nha_moi.yaml
ros2 launch g1_mujoco sim.launch.py rviz:=true nav:=true slam:=true            # vừa vẽ bản đồ vừa đi
```

Trong RViz chọn **2D Goal Pose**, bấm vào chỗ muốn tới và kéo theo hướng robot sẽ quay mặt. Robot phải đang
đứng hoặc đi. Định vị bị lệch thì dùng **2D Pose Estimate** chỉ lại vị trí robot.

## Báo cáo thuật toán điều khiển

`report/dieu_khien_humanoid.pdf`. Sửa file `.tex` cùng tên trong VSCode rồi lưu là PDF tự cập nhật (LaTeX Workshop + tectonic).
`report/thu_nghiem.py`, `mpc_lipm.py`, `wbc_g1.py` (cần `osqp`) để tự thử nghiệm; `make_figures.py` và `render_robot.py` vẽ lại các hình.

## Kiểm tra

```bash
colcon test --packages-select g1_mujoco && colcon test-result --verbose
```

**Chỉ dùng cho mô phỏng.** Gain, động tác tay và cách đứng dậy chưa phù hợp để chạy trên robot thật.
