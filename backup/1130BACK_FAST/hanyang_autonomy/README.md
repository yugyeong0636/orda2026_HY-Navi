# 참가자 수정 영역
패키지 이름은 hanyang_autonomy, launch 파일은 launch/participant.launch.py로 고정합니다.
인지·판단·제어, 설정, 모델, 여러 노드는 이 패키지 안에서 자유롭게 구성합니다.
실행 후 추가 입력 없이 작동해야 합니다.

```bash
ros2 launch hanyang_autonomy participant.launch.py
```

전용 명령의 stamp는 최신 센서 메시지의 stamp를 복사합니다.
ROS의 Unix 시각을 넣으면 Unity의 시계와 다르므로 거부됩니다.
원본 센서 출력은 고정되며 내부 축소·ROI·프레임 스킵은 자유입니다.

## 구성

| 파일 | 역할 |
| --- | --- |
| `hanyang_autonomy/tuning.py` | 모든 튜닝 상수. 값마다 그 값을 만든 주행 근거가 주석으로 남아 있음 |
| `hanyang_autonomy/vision.py` | 카메라 → 주행가능영역 오차·곡률, 신호등 램프 |
| `hanyang_autonomy/lidar.py` | 스캔 → 코리도어 장애물, 통과 측면, 트랙 유지 |
| `hanyang_autonomy/control.py` | 조향 법칙(PID + 피드포워드), 속도 상한, 교착 탈출 |
| `hanyang_autonomy/lights.py` | 출발 대기, 정지선 접근, 적색 래치 |
| `hanyang_autonomy/telemetry.py` | 1 Hz 상태 로그, `ORDA_TRACE` 지정 시 20 Hz CSV |
| `hanyang_autonomy/main_node.py` | 구독·발행과 20 Hz 틱 순서만 |

## 테스트

ROS 없이 돕니다. 가짜 `rclpy`와 합성 프레임·스캔으로 노드를 270틱 주행시켜
명령을 검사합니다. `pytest`와 `opencv-python`, `numpy`만 있으면 됩니다.

```bash
cd ros2_ws/src/hanyang_autonomy && python -m pytest test -q
```

`test/golden.csv`는 현재 코드가 내는 명령을 그대로 기록한 기준값입니다.
주행을 의도적으로 바꿨을 때만 다시 녹음합니다 — 실패 diff를 먼저 읽으세요.

```bash
cd ros2_ws/src/hanyang_autonomy && python test/record_golden.py
```
