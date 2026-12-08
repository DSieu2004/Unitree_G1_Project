cmake_minimum_required(VERSION 3.8)
project(g1_description NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY launch meshes mjcf rviz urdf DESTINATION share/${PROJECT_NAME})

ament_package()
