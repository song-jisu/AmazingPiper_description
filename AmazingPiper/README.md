# AmazingPiper

Piper 6축 팔 + 원본 팔 메시에서 추출한 D자 끼움부 수용 플랜지 + 50 mm 개방형 어댑터 + 오른쪽 Amazing Hand를 결합했습니다. 폴더 이름은 `AmazingPiper`, ROS 2 패키지 이름은 `amazing_piper_description`입니다.

주 모델: **`urdf/AmazingPiper.urdf`**. 실행할 때 이 폴더 전체가 필요합니다.

![결합 모델](docs/AmazingPiper_preview.png)

## 원본 Piper가 다른 모델이었나?

제공된 Piper URDF는 끝단의 6홀 원판까지 있는 팔 모델입니다. 제공된 그리퍼 STL과 같은 모델의 팔 STL에는 그 위에 장착하는 수용 플랜지가 별도로 들어 있습니다. 따라서 6홀 원판과 D자 끼움 방식은 함께 존재할 수 있습니다. 이 패키지는 기존 팔의 관절 정의를 유지하고, 실제 팔 메시에서 추출한 수용부를 추가했습니다. 임의의 원통으로 대체하지 않았습니다.

[원본 저장소](https://github.com/agilexrobotics/open_piper_description/tree/master/meshes/stl_exports)의 이름은 다음 뜻입니다.

| 이름 요소 | 의미 |
|---|---|
| `piper` / `piper_x` | 팔 모델 Piper / Piper X |
| `600` / `612` | 쌍팔의 베이스 간격 600 / 612 mm. 팔 길이가 아님 |
| `d435` / `dabai` | 카메라 D435 / Dabai |
| `part_NN_arm.stl` | 여러 부품이 합쳐진 팔 전체 STL. 관절별 메시가 아님 |
| `part_NN_gripper.stl` | 그리퍼 조립체 STL. 번호는 모델 폴더마다 달라짐 |

제공된 `AmazingHand/cad/stl/piper_gripper.stl`은 `open_piper600_d435/part_12_gripper.stl`과 바이트 단위로 동일했습니다. 이와 짝인 `part_05_arm.stl`에서 8 mm 두께의 수용부를 추출했습니다. 다른 폴더의 부품을 섞지 않았습니다. 원본 저장소의 커밋과 해시는 `config/provenance.json`에 기록했습니다.

## 나사 구멍 기준 정렬

| 연결 | 적용한 기준 |
|---|---|
| Piper 원판 → 수용 플랜지 | 원판의 PCD 27 mm 나사 6개와 수용부의 하부 6홀 중심을 대응 |
| 수용 플랜지 → 어댑터 | 측면 4개 나사의 축을 45°, 135°, 225°, 315°에 맞춤 |
| 하부 플랜지 → 상부 프레임 | Z축 +90° |
| 어댑터 → 오른손 | 손목 STEP의 9개 구멍 축과 어댑터 구멍 축을 대응 |

수용부 측면 구멍은 접합면 아래 **4.0 mm**에 있습니다. 앞서 만든 어댑터의 3.5 mm 위치를 0.5 mm 내려 **`cad/Piper_AmazingHand_50mm_aligned.step`**으로 수정했습니다. 앞서 생성한 `...access.step`과 비교하면 이 부분이 변경되었습니다. 원본 STL의 조립체별 회전 방향도 달랐으므로 측면 4홀을 기준으로 수용부 방향을 다시 정규화했습니다.

수용부 6홀은 회전 대칭이므로 가능한 장착 각도 중 URDF 끝단과 가장 가까운 약 +15°를 선택했습니다. 실제 장착 시에도 모델의 측면 나사 방향과 손 방향을 함께 맞춰야 합니다. 이 값은 기하학적인 조립 정렬이며, 하드웨어 영점 보정값은 아닙니다.

기본 URDF에서 하부 플랜지 기준 상부 프레임의 회전각은 +90°입니다. 상부 프레임 기준 손목 yaw는 −30°입니다. J6와 손가락 영점은 그대로입니다. 기존 0° 모델은 `urdf/AmazingPiper_adapter0.urdf`로 보관합니다. STEP 조립도는 변경 전 방향입니다. 실물 체결 각도와 영점은 별도 확인이 필요합니다.

`adapter_open_frame` 기준으로 손목 루트의 고정 연결은 다음과 같습니다.

```xml
<origin xyz="0 0 0.0488" rpy="0 0 -0.523598775598"/>
```

손목 삽입부가 1.2 mm 들어가므로 손목 루트 이동량은 48.8 mm이고, **접합면 간 거리는 50 mm**입니다. 수용 플랜지가 원판 위로 8 mm 올라오므로 기존 Piper 원판부터 Hand 접합면까지는 약 58 mm입니다. `hand_mount_frame`은 손목 접합면 프레임이며, 손끝 TCP는 아닙니다.

기존 Piper/Hand 메시와 수용부는 m 단위입니다. 어댑터 STL과 추가한 손바닥·손등 커버 STL은 mm 단위이므로 URDF에 `scale="0.001 0.001 0.001"`을 적용했습니다. STEP 단위는 mm입니다.

## 파일 선택

| 파일 | 용도 |
|---|---|
| `urdf/AmazingPiper.urdf` | 전체 가동 모델. `package://` 경로 사용 |
| `urdf/AmazingPiper.portable.urdf` | 동일 모델, `../meshes` 상대 경로. 상대 경로를 지원하는 외부 뷰어용 |
| `urdf/AmazingPiper_control.urdf` | 14개 구동 관절 슬라이더 생성용 보조 파일. 전체 표시 모델로 사용하지 않음 |
| `cad/Piper_AmazingHand_50mm_aligned.step` | 나사 높이를 수정한 최종 어댑터 2부품 STEP |
| `cad/open_frame.step`, `cad/piper_flange.step` | 개별 어댑터 부품 |
| `config/hand_kinematics.json` | 원본 손의 루프 연결 및 URDF 관절 대응 |
| `validation/model_validation.json` | 구조·경로·변환·구멍 정렬·손 링크 폐루프 검사 결과 |
| `validation/receiver_radial_alignment.json` | 수용부 STL의 실제 측면 보어와 최종 STEP의 축 비교 |

## 손바닥·손등 커버

원본 오른손 MJCF에는 외부 커버가 포함되어 있지 않아, 원본 CAD의 `R-Palm_Shell`과 `R-Top_Shell`을 추가했습니다. 두 커버는 손목 루트 링크에 visual/collision 메시로 붙이며 손판과 동일한 CAD 좌표 변환을 사용합니다. 각 커버의 손판 체결 구멍 2개가 일치하는 것을 확인했습니다. 커버 질량·관성은 따로 보정하지 않았습니다. 검증 결과는 `validation/cover_validation.json`, `validation/cover_cad_mount_axes.json`에 있습니다.

## ROS 2에서 표시

ROS 2 워크스페이스의 `src/AmazingPiper`로 **폴더 전체**를 복사한 뒤 실행합니다. 런타임에 원본 `piper`, `AmazingHand`, `created_mesh` 폴더는 필요하지 않습니다.

```bash
cd ~/amazing_piper_ws
rosdep install --from-paths src --ignore-src -r -y
colcon build --symlink-install --packages-select amazing_piper_description
source install/setup.bash
ros2 launch amazing_piper_description display.launch.py
```

화면 없이 프레임과 관절 상태만 게시하려면 다음과 같이 실행합니다.

```bash
ros2 launch amazing_piper_description display.launch.py use_gui:=false use_rviz:=false
```

팔 관절 이름은 원본처럼 `joint1`~`joint6`, 손 모터는 `ah_finger1_motor1`~`ah_finger4_motor2`입니다. 슬라이더에는 팔 6개와 손 모터 8개가 나타납니다. 직접 자세를 지정할 때는 `/amazing_piper/command_joint_states`에 이 관절 이름과 rad 단위 위치를 보내면 됩니다. 이것은 시각화용 자세 입력이며 하드웨어 구동 토픽이 아닙니다.

## Amazing Hand의 링크 구조

제공된 오른손 모델은 URDF가 아닌 MJCF였으므로 이를 변환했습니다. 손은 폐루프 링크 구조를 가지며 원본에는 20개의 site 연결 제약이 있습니다. URDF 트리에서는 이 제약을 직접 표현할 수 없어, 수동 ball 관절을 Z/Y/X 회전으로 펼치고 별도 수치 해석기로 수동 관절의 자세를 계산합니다.

전체 모델은 73 links / 72 joints입니다. 구동 관절은 14개이고, 손의 수동 관절 좌표는 48개입니다. `display.launch.py`는 모터 슬라이더 값으로 수동 관절을 계산해 완전한 `/joint_states`를 게시합니다. 루프 해석에 실패하면 마지막 유효 손 자세를 유지하고 로그를 남깁니다. 중립 근처 여러 자세에서 해석을 확인했으며, 모든 관절 범위의 해가 검증된 것은 아닙니다. 계산 속도는 호스트에 따라 달라집니다.

다른 URDF 로더에서 파일만 읽으면 이 폐루프 해석기가 자동으로 실행되지는 않습니다. 물리 시뮬레이터에서 작동시키려면 원본 MJCF의 제약을 해당 시뮬레이터 방식으로 적용해야 합니다.

## 어댑터와 조립 순서

보드는 46×10×13 mm를 기준으로 여유 48×12×15 mm를 확보했으며, 하부 플랜지의 양끝 받침 위에 걸치도록 했습니다. 케이블 통과구는 10×5 mm입니다. 보드와 케이블, 체결 나사는 URDF에 별도 실물 부품으로 추가하지 않았습니다.

1. 보드와 하부 플랜지를 뺀 상태에서 열린 프레임에 오른손을 먼저 체결합니다.
2. Piper에 하부 플랜지를 끼우고 측면 나사 4개로 체결합니다.
3. 프레임과 하부 플랜지를 별도의 서비스 나사 4개로 연결합니다.
4. 보드를 옆 창으로 넣어 받침 위에 올리고 케이블을 통과시킵니다.

손목 나사 9개에 대해 하부 접근 경로의 축 Ø4 mm와 홀더 Ø8 mm 여유를 어댑터 CAD에서 검사했습니다. 하부 플랜지와 보드가 장착된 상태에서는 같은 경로로 조일 수 없으므로 위 순서로 조립합니다. 실제 드라이버와 나사머리 형상은 미제공 상태입니다. 측면 Ø2.5 mm 파일럿 구멍에는 나선산이 모델링되어 있지 않습니다.

## 검증 범위

연결 트리가 하나로 이어지는지, 중복 link/joint와 누락 메시가 없는지, MJCF→URDF 변환이 같은 링크 변환을 만드는지, 손 링크 폐루프가 닫히는지 검사했습니다. 최종 수치와 검사하지 못한 항목은 `validation`에 있습니다. 표시 이미지는 생성된 URDF의 메시와 변환으로 렌더링했습니다.

현재 Windows 호스트에서는 ROS 2/RViz 실행 검증을 하지 못했습니다. 모델은 기구학·시각화용이며, 진짜 로봇 제어기와 MoveIt/SRDF는 포함하지 않습니다. 손의 원본 루트 질량 1e-9 kg, 모터 토크/속도 1 Nm/10 rad/s, 수용부 질량 0.05 kg은 미검증 또는 임시값입니다. 어댑터 관성은 밀도 1240 kg/m³의 균일 PLA 실체로 계산했으며 나사·보드 질량을 제외했습니다. 물리 시뮬레이션에는 질량·관성 및 접촉/폐루프 제약 보완이 필요합니다. 출력 공차, 실제 끼움, 나사 길이와 강도는 실물에서 확인해야 합니다.

오프라인 검사 재실행은 Python + NumPy로 가능합니다.

```bash
python3 scripts/validate_model.py
```

`scripts/build_model.py`는 원본 프로젝트의 인접 소스와 OpenCascade 런타임을 사용한 재생성 스크립트입니다. 패키지를 다른 PC로 복사해 실행할 때 이 스크립트를 다시 실행할 필요는 없습니다.

## 출처

- 팔 URDF/7개 링크 메시: 제공된 로컬 Piper, [agilexrobotics/piper_ros](https://github.com/agilexrobotics/piper_ros/tree/noetic).
- 수용부: [agilexrobotics/open_piper_description](https://github.com/agilexrobotics/open_piper_description), 고정 커밋은 provenance 참조.
- 오른손 CAD/메시/MJCF: [pollen-robotics/AmazingHand](https://github.com/pollen-robotics/AmazingHand), 제공된 로컬 버전. 소프트웨어 Apache-2.0, 기계 설계 CC BY 4.0.
- 수정: 어댑터 제작·측면 구멍 높이 수정·수용부 추출/정렬·MJCF→URDF 변환·시각화용 폐루프 자세 게시기 추가.

원본 라이선스와 자세한 출처는 `licenses/`에 보관했습니다.
