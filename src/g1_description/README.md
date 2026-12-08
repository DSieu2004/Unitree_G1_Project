# g1_description

Unitree G1 29 DoF. `mjcf/` và `meshes/` từ unitree_mujoco (commit 1eb6642), `urdf/` từ unitree_ros
(commit de7f712, `robots/g1_description/g1_29dof.urdf`). Chỉ sửa đường dẫn mesh, bỏ thẻ `<mujoco>` và thêm
`d435_optical_frame` trong URDF. `mjcf/scene_rooms.xml` (căn nhà nhiều phòng) là tự thêm; chọn cảnh bằng `world`
trong `g1_mujoco/config/sim.yaml`.

Xem robot và kéo thanh trượt đổi tư thế, không cần mô phỏng:

```bash
ros2 launch g1_description display.launch.py
```
