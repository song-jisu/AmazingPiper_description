cmake_minimum_required(VERSION 3.8)
project(amazing_piper_description)
find_package(ament_cmake REQUIRED)
install(DIRECTORY meshes launch rviz licenses
  DESTINATION share/${PROJECT_NAME})
install(FILES urdf/AmazingPiper.urdf urdf/AmazingPiper_control.urdf
  DESTINATION share/${PROJECT_NAME}/urdf)
install(FILES config/hand_kinematics.json
  DESTINATION share/${PROJECT_NAME}/config)
install(FILES README.md DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/closed_loop_joint_state_publisher.py
  DESTINATION lib/${PROJECT_NAME})
install(FILES scripts/kinematics.py DESTINATION lib/${PROJECT_NAME})
ament_package()
