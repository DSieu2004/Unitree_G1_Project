from collections import defaultdict
from pathlib import Path

from setuptools import setup

name = 'g1_mujoco'
data_files = defaultdict(list)
data_files['share/ament_index/resource_index/packages'].append(f'resource/{name}')
data_files[f'share/{name}'].append('package.xml')
for folder in ('launch', 'config', 'maps', 'policies'):
    for path in Path(folder).rglob('*'):
        if path.is_file() and '__pycache__' not in path.parts:
            data_files[f'share/{name}/{path.parent}'].append(str(path))

setup(
    name=name,
    version='0.1.0',
    packages=[name],
    data_files=list(data_files.items()),
    install_requires=['setuptools'],  # mujoco, onnxruntime: xem requirements.txt ở gốc workspace
    zip_safe=True,
    maintainer='dinhsieu',
    maintainer_email='user@example.com',
    description='Mô phỏng Unitree G1 trong MuJoCo, điều khiển qua ROS2',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={'console_scripts': ['sim_node = g1_mujoco.sim_node:main']},
)
