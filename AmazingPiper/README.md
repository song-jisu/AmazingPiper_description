# AmazingPiper

Piper 6축 팔, D자 수용 플랜지, 50 mm 개방형 어댑터와 오른쪽 Amazing Hand를 결합한 ROS 2 시각화 패키지이다. ROS 패키지 이름은 `amazing_piper_description`이다.

## 실행

이 패키지를 ROS 2 워크스페이스의 `src/AmazingPiper`에 배치한다.

```bash
cd ~/amazing_piper_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select amazing_piper_description
source install/setup.bash
ros2 launch amazing_piper_description display.launch.py
```

ROS 2 Jazzy에서 빌드 및 실행을 확인했다. 공유 폴더에서 실행 권한이 지원되지 않으면 Linux 파일시스템에 빌드·설치하고 `--symlink-install`을 사용하지 않는다.

화면 없이 관절 상태와 TF만 게시하려면 다음과 같이 실행한다.

```bash
ros2 launch amazing_piper_description display.launch.py use_gui:=false use_rviz:=false
```

## 배포 파일

- `urdf/AmazingPiper.urdf`: 전체 모델.
- `urdf/AmazingPiper_control.urdf`: 구동 관절 슬라이더용 보조 모델.
- `meshes/`: 모델의 시각·충돌 메시.
- `launch/`, `rviz/`: 실행 및 화면 설정.
- `config/hand_kinematics.json`: 손 폐루프 기구학 데이터.
- `scripts/closed_loop_joint_state_publisher.py`, `scripts/kinematics.py`: 손 수동 관절을 계산하는 실행 코드.
- `licenses/`: 원본 라이선스와 출처.

CAD, 원본 모델, 개발 기록, 이미지 및 대체 URDF는 로컬 보관 자료이며 `.gitignore`로 배포에서 제외한다. 모델 생성 코드는 실행에 필요하지 않다.

## 관절 조작

슬라이더는 팔 `joint1`~`joint6`과 손 `ah_finger1_motor1`~`ah_finger4_motor2`를 조작한다. `/amazing_piper/command_joint_states`는 rad 단위의 시각화 자세 입력이다. 하드웨어 구동 토픽이 아니다.

전체 모델은 73 links / 72 joints이다. 구동 관절은 14개이며 손의 수동 관절 좌표는 48개이다. 실행 코드는 손의 폐루프 제약을 풀어 `/joint_states`를 게시한다. 해석에 실패하면 마지막 유효 손 자세를 유지한다. 모든 관절 범위에서의 수렴은 검증하지 않았다.

RViz에서 `Move Camera`를 선택하면 왼쪽 드래그로 회전, 가운데 버튼 드래그로 이동, 휠로 확대·축소한다.

## 모델 범위

기본 모델의 하부 플랜지 기준 상부 프레임 회전은 Z축 +90°, 상부 프레임 기준 손목 yaw는 −30°이다. 손바닥·손등 커버를 포함한다. 실제 체결 각도와 영점은 별도 확인이 필요하다.

모델은 기구학·시각화용이다. 하드웨어 제어기와 MoveIt/SRDF는 포함하지 않는다. 일부 질량·관성과 모터 effort/velocity는 임시값이다. 물리 시뮬레이션에는 동역학 파라미터 및 폐루프 제약 보완이 필요하다.

## 출처

팔은 AgileX Robotics의 Piper, 손은 Pollen Robotics의 AmazingHand를 바탕으로 구성했다. 수용부 추출·정렬, 어댑터 제작, MJCF→URDF 변환 및 시각화용 폐루프 자세 게시기를 추가했다. 원본 라이선스와 수정 내역은 `licenses/THIRD_PARTY.md` 및 동봉한 라이선스 파일에 기록되어 있다.
