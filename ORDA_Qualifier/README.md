# Hanyang ERICA ORDA Qualifier
참가자 수정 영역은 ros2_ws/src/hanyang_autonomy 하나입니다.

## OS별 배포 ZIP
- Mac: `ORDA_Qualifier-macOS.zip`. 수동연습.command 또는 simulator의 app 실행.
  ROS 연결까지 하려면 Docker Desktop을 켜고 최초 설치.command, 이후 실행.command 실행.
- Windows x64: `ORDA_Qualifier-Windows.zip`. 수동연습.bat 또는 simulator의 exe 실행.
  ROS 연결까지 하려면 최초 설치.bat, 이후 실행.bat 실행.

## Windows 참가자: Docker 없이 실행
Windows용 공식 ZIP을 압축 해제한 뒤 다음 순서로 사용합니다.

1. **Windows 가상 머신 기능 확인**
   - Win + R → `optionalfeatures` 입력 → Enter
   - **Linux용 Windows 하위 시스템**, **Windows 하이퍼바이저 플랫폼**, **가상 머신 플랫폼**이 체크되어 있는지 확인
   - 꺼져 있으면 체크 → 확인 → 재부팅하세요.

2. `설치.bat` 더블클릭: WSL2 / Ubuntu 24.04 및 ROS2 Jazzy 설치.
3. WSL 최초 설치 시 재부팅이 필요할 수 있습니다. Ubuntu를 시작 메뉴에서 열어
   Linux 사용자명·비밀번호를 만든 다음 `설치.bat`을 다시 실행합니다.
4. `ros2_ws/src/hanyang_autonomy` 안의 코드를 수정합니다.
5. `실행.bat` 더블클릭: 패키지 검사·새 빌드, ROS 연결 서버, 참가자 코드,
   `simulator/ORDA_Qualifier.exe`를 자동으로 실행합니다.
6. 시뮬레이터 창을 닫으면 해당 ROS 세션도 종료합니다. 코드를 수정하면 다시 실행합니다.

별도 Docker, Windows Python, Unity Editor는 필요하지 않습니다. 최초 설치는 인터넷과
관리자 승인이 필요합니다. 빌드 실패는 `logs/native-ros.log`,
`logs/native-ros-error.log`에서 확인합니다. 기존 Docker/ROS 세션은 먼저 종료하세요.
x64 PC 기준이며 Windows ARM PC는 지원하지 않습니다.

## Docker 실행 (선택)
Docker Desktop (Linux는 Docker Engine + Compose), 호스트 Python 3가 필요합니다.
설치/이미지 빌드에는 인터넷이 필요하지만 경기 컨테이너에는 외부 네트워크가 없습니다.

```bash
bash scripts/build.sh
bash scripts/validate.sh
bash scripts/run.sh
```

Windows에서 Docker를 선택하면 이미지 준비 후 powershell -File scripts/run.ps1을 사용합니다.
Windows build/validate/submit은 Python 스크립트 또는 Git Bash에서 실행할 수 있습니다.

## 수동 조작
화면의 `MANUAL: OFF` 버튼을 누르면 수동조작을 켤 수 있습니다.
WASD/방향키로 운전하고 Space로 제동합니다.
`MANUAL: ON`을 다시 누르면 ROS 자율주행으로 돌아갑니다. 모드 전환 시 기존 목표 명령은 0으로 초기화합니다.
수동으로만 연습할 때는 app/exe만 열어도 됩니다. ROS 센서 연결은 실행 스크립트를 사용하세요.
공식 기록은 대회 채점 서버에서 측정합니다.

## 참가자 실행 규격
```bash
ros2 launch hanyang_autonomy participant.launch.py
```
패키지 내 여러 노드는 자유이나 차량 명령 발행자는 하나만 허용합니다.
제공 스타터는 센서를 구독하고 정지 명령만 보냅니다.

## 센서와 차량
- /orda/camera/front/image_raw: 640x360 rgb8, 목표 30 Hz.
- /orda/scan: 전방 180도, 121 rays, 0.15~35m, 목표 10 Hz.
- /orda/vehicle/speed: 현재 속도 m/s, 목표 20 Hz.
- /orda/vehicle/command: orda_interfaces/msg/OrdaDriveCommand.
- 명령: target_speed_mps와 steering_command (-100 좌회전, +100 우회전).
- stamp: 최신 센서 header.stamp 복사, frame_id=base_link, sequence는 세션마다 증가.
- 원본 센서는 고정. 영상 축소·ROI·프레임 스킵은 자유.
- odometry, IMU, 랩, 정답 위치, 채점 토픽, /clock은 제공하지 않습니다.
- 대회 규정은 공식 사이트의 룰북을 확인하세요.

## 제출
```bash
bash scripts/validate.sh
bash scripts/submit.sh TEAM_Hanyang_submission.zip
```
hanyang_autonomy/만 압축됩니다. 다른 패키지·심볼릭 링크 금지, 최대 200 MiB.
빌드까지 확인하려면 `bash scripts/validate.sh ros2_ws/src/hanyang_autonomy --build`를 실행합니다.

## 종료
docker compose down으로 ROS와 참가자 서비스를 종료합니다.

## 센서 확인
공식 ROS 환경에서 ros2 run orda_tools topic_monitor로 발행률을 확인합니다.
ros2 run orda_tools sensor_snapshot --output /tmp/orda-sensors로 카메라와 LiDAR PNG를 저장합니다.
컨테이너 내부 파일은 docker compose cp ros:/tmp/orda-sensors ./sensor-preview로 꺼낼 수 있습니다.
