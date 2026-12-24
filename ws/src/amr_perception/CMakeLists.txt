cmake_minimum_required(VERSION 3.8)
project(amr_perception NONE)
find_package(ament_cmake REQUIRED)
install(DIRECTORY launch models config worlds DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/detector_node.py scripts/floor_node.py scripts/viewer_node.py
  DESTINATION lib/${PROJECT_NAME})
ament_package()
