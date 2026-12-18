cmake_minimum_required(VERSION 3.8)
project(amazing_piper_description)
find_package(ament_cmake REQUIRED)
install(DIRECTORY urdf meshes cad config source_models launch rviz docs licenses validation
  DESTINATION share/${PROJECT_NAME})
install(FILES README.md DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/closed_loop_joint_state_publisher.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/kinematics.py DESTINATION lib/${PROJECT_NAME})
ament_package()
