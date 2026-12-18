# AgileX Piper

Go2 에 얹을 6축 팔. [`GO2_locomotion`](../../..) 의 L1 이 쓰는 유일한 실제 팔 모델이다.

## 출처

| | 출처 | 무엇을 신뢰하나 |
| --- | --- | --- |
| `urdf/piper.urdf` | [agilexrobotics/piper_ros](https://github.com/agilexrobotics/piper_ros) `noetic` 브랜치, `src/piper_description/urdf/piper_description.urdf` | **기구학과 관성 둘 다** |
| `urdf/piper_no_gripper.urdf` | 같은 곳, `piper_no_gripper_description.urdf` | 그리퍼 없는 판 (4.17 kg) |
| `mjcf/piper.xml` | 같은 곳, `mujoco_model/piper_description.xml` | **관성만.** 기구학은 구버전이다 |
| `inertial.yaml` | 위 URDF 에서 자동 생성 | 정본 관성표 |

**Go2 와 정반대다.** Go2 는 URDF 관성이 망가져 MJCF 를 정본으로 삼았지만,
Piper 는 URDF 가 정본이고 MJCF 쪽이 뒤처져 있다. 습관으로 고르면 틀린다.

메시 경로는 상대경로로 고쳐 두었다. `dae/` 와 카메라·v100 변형은 안 가져왔다 (61 MB → 18 MB).

## MJCF 는 구버전 URDF 에서 뽑혔다

**`joint2` 마운트 피치가 다르다.**

| | 값 | |
| --- | --- | --- |
| `urdf/piper.urdf` | **0.1359 rad** | 현재 |
| `mjcf/piper.xml` | **0.10095 rad** | `piper_description_old.urdf` 와 **0.0003 mm 이내로 일치** |
| 차이 | **2.002 deg** | |

어깨 한 자리의 2도가 아래로 전부 전파된다.

| | URDF | MJCF | 차이 |
| --- | --- | --- | --- |
| `link3` 원점 | `(-0.2824, 0, 0.1616)` | `(-0.2836, 0, 0.1517)` | **9.96 mm** |
| 손목(`link6`) 원점 | `(0.0561, 0, 0.2132)` | `(0.0550, 0, 0.2033)` | **9.95 mm** |
| 팔 COM (base 제외) | `(-0.0731, 0.0001, 0.1677)` | `(-0.0738, 0.0001, 0.1606)` | **7.05 mm** |

**질량과 링크 국소 COM 은 완전히 일치한다** (11개 링크, 질량 최대차 0.009 g, COM 최대차 0.0007 mm).
갈리는 것은 기구학뿐이다.

> **L0 의 판정 기준이 수평 20 mm 다.** MJCF 를 쓰면 팔 COM 이 7 mm 틀린 채로 시작한다 —
> 기준의 3분의 1을 출처 선택 하나로 까먹는 셈이다. 그래서 URDF 를 정본으로 잡았다.

`v100` 변형은 또 다른 하드웨어 개정판이다 (`joint2` rpy 가 `1.5708 -0.034907 -1.5708`, yaw 까지 다르다).
**섞어 쓰면 안 된다.** 안 가져온 이유다.

## 질량 — 어느 숫자를 말하는지 밝힐 것

| | 질량 | 무엇 |
| --- | --- | --- |
| `piper.urdf` | **4.6700 kg** | 그리퍼 포함 |
| `piper_no_gripper.urdf` | **4.1700 kg** | 그리퍼 제외 |
| AgileX 공칭 | 4.2 kg | 그리퍼 제외 쪽과 맞는다 |

`GO2_locomotion` 의 `payload_env_cfg.py` 가 적어둔 "Piper 4.16 kg" 은 **그리퍼 없는 판**이다.
그리퍼를 달면 0.5 kg 이 더 붙는다.

```yaml
# 모든 관절 0, base_link 기준
전체 질량 : 4.6700 kg
전체 COM  : (-0.058158, 0.000103, 0.140094) m
```

## 자세에 따라 얼마나 움직이는가

관절 6개를 한계 안에서 5등분해 쓸어본 값 (그리퍼 포함, `base_link` 기준):

| | |
| --- | --- |
| COM 수평반경 | **0.0003 ~ 0.2588 m** |
| COM 높이 | 0.124 ~ 0.352 m |
| 손목 수평반경 | 최대 **0.6248 m** |

`payload_env_cfg.py` 의 `PAYLOAD_RADIUS = (0.0, 0.30)` 는 이 COM 범위를 덮는다.
**손목 0.625 m 를 덮는 값이 아니다** — 페이로드는 팔 전체의 합성 COM 이지 손끝이 아니다.

## 관절 한계

| 관절 | 범위 (rad) | effort | velocity |
| --- | --- | --- | --- |
| `joint1` | −2.618 ~ 2.618 | 100 | 5 |
| `joint2` | 0 ~ 3.14 | 100 | 5 |
| `joint3` | −2.967 ~ 0 | 100 | 5 |
| `joint4` | −1.745 ~ 1.745 | 100 | 5 |
| `joint5` | −1.22 ~ 1.22 | 100 | 5 |
| `joint6` | −2.0944 ~ 2.0944 | 100 | 3 |
| `joint7` / `joint8` | 0 ~ 0.035 (prismatic) | 10 | 1 |

**`effort=100` 은 실제 값이 아니라 자리채움이다.** 여섯 관절이 전부 같은 값인데,
어깨와 손목이 같은 토크를 낼 리 없다. 시뮬 액추에이터를 여기서 베껴오면 안 된다.

## 주의

- **`dummy_link` 가 루트다.** `base_link` 는 그 자식이고 `base_to_dummy` 는 고정 관절이다. 루트를 `base_link` 로 가정하고 순회하면 죽는다
- 축은 전부 `0 0 1` 이고 방향은 `origin` 의 `rpy` 가 정한다 (SolidWorks 내보내기 관습)
- `joint7` / `joint8` 은 그리퍼 손가락이다. 보행 실험에서는 **고정으로 두는 편이 맞다**

## 검증

`GO2_locomotion/scripts/make_inertial_piper.py` 가 매번 대조한다:

| 검사 | 결과 |
| --- | --- |
| MJCF 를 **MuJoCo 로 직접** 읽은 링크 국소 질량·COM vs URDF | 질량 0.009 g, COM 0.0007 mm |
| `joint2` 피치가 **아는 그 불일치인지** | URDF 0.1359 / MJCF 0.10095 — 벗어나면 실패 |

두 번째가 중요하다. 상류가 어느 쪽이든 고치면 **조용히 넘어가지 않고 여기서 걸린다.**
