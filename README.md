# OpenCV 다중 객체 추적기

코디세이 A3-2 **영상 속 움직이는 사람·물건을 따라가며 표시해주기** 과제입니다. 웹캠이나 동영상에서 움직이는 영역을 찾아 객체별 ID와 이동 경로를 그립니다. 미리 등록한 물체가 보이면 빨간 윤곽선과 `TARGET DETECTED`를 표시합니다. 두 대상이 겹칠 때 ID가 어떻게 변하는지는 [실험 보고서](REPORT.md)에서 확인할 수 있습니다.

![실제 앱에서 재생한 데모의 32번 프레임. 라벨과 원형 물체에 각각 ID와 궤적이 있고 등록 라벨에 빨간 윤곽선이 표시된다.](docs/demo.jpg)

## 실제 실행 결과

2026년 12월 1일, 동봉한 8초 데모와 등록 라벨을 사용해 아래 명령을 실행했습니다. 앱은 종료 코드 **0**으로 정상 종료했습니다.

```console
$ .venv/bin/python app.py --source assets/demo.mp4 --target assets/target.png --headless --output output/runtime-check.mp4
처리 96프레임 | 표적 검출 65프레임 | 구역 진입 0건
```

저장한 MP4를 다시 디코딩해 입력과 출력이 모두 **960×440, 12 FPS, 96프레임**임을 확인했습니다. [실행 로그와 종료 코드](docs/run-evidence.txt) · [이 실행에서 저장된 결과 영상](docs/demo-overlay.mp4)

## 실행

Python 3.10 이상을 권장합니다. 저장소를 내려받은 뒤 아래 명령을 실행하면 카메라 없이 8초짜리 데모가 재생됩니다. 라벨과 원형 물체가 양쪽에서 접근해 중앙에서 교차합니다.

```bash
git clone https://github.com/mov-hyun/cdsy-a3-2-multi-object-tracker.git
cd cdsy-a3-2-multi-object-tracker
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Windows PowerShell에서는 가상환경을 `.\.venv\Scripts\Activate.ps1`로 활성화합니다. 웹캠은 `python app.py --camera 0`으로 엽니다. 직접 촬영한 영상과 등록 사진을 쓰려면 두 파일의 경로를 전달합니다. 표적 사진은 글자나 무늬가 뚜렷한 평면 물체를 가까이 찍으면 좋습니다.

```bash
python app.py --source my-video.mp4 --target my-label.png
```

| 조작 | 동작 |
|---|---|
| `p` | 현재 프레임에서 일시정지하거나 이어서 재생 |
| `s` | 화면의 박스·궤적·프레임 번호를 포함한 PNG를 `output/`에 저장 |
| `q` 또는 Esc | 종료 |
| 마우스 왼쪽 드래그 | 영상 위에 사각형 구역 지정. 객체 중심이 들어오면 경고를 표시하고 프레임·ID·좌표를 CSV에 기록 |

왼쪽 위 FPS는 연속 처리 프레임 사이의 실제 시간으로 계산합니다. 파일을 창에 띄울 때는 원본 재생 속도에 맞추며 일시정지 시간은 계산에서 제외합니다. 위의 키와 마우스 조작은 앱 창에서 동작합니다. `--headless`로 영상 파일을 열면 키 입력을 기다리지 않고 마지막 프레임까지 처리합니다.

## 실험해 보기

| 확인할 내용 | 명령 |
|---|---|
| 두 객체의 교차 전후 ID | `python app.py --source study/videos/cross.mp4` |
| 같은 영상에 칼만 위치 예측 적용 | `python app.py --source study/videos/cross.mp4 --method kalman` |
| 멈춘 객체와 느린 배경 학습 | `python app.py --source study/videos/stop.mp4 --learning-rate 0.001` |
| 통과 10회의 구역 진입 CSV | `python app.py --source study/videos/single.mp4 --zone 120 60 200 140 --headless` |
| 결과 MP4 저장 | `python app.py --headless --output output/demo.mp4` |

출력 MP4에는 새 파일명을 사용합니다. 매칭 방법은 `greedy`, `hungarian`, `iou`, `kalman` 중 하나를 선택할 수 있습니다. 전체 옵션은 `python app.py --help`에 있습니다.

## 구현과 검증

- [vision.py](vision.py)는 MOG2로 전경을 분리하고 그림자 제거, 열림·닫힘, 윤곽 면적 필터를 거쳐 검출 박스를 구합니다. 등록 사진과 프레임 사이의 ORB 대응점은 해밍 거리와 RANSAC 평면 변환으로 검사합니다.
- [tracker.py](tracker.py)는 기본적으로 중심 간 거리가 짧은 순서로 일대일 매칭합니다. 새 객체에는 새 ID를 부여하고, 12프레임까지 관측이 끊긴 ID를 보존합니다. 직접 구현한 NumPy Hungarian 할당, 박스 IoU, 칼만 예측도 같은 인터페이스로 비교합니다.
- [REPORT.md](REPORT.md)에 통제 영상 30회, 등록 물체의 회전·가림·조명 실험, 실사 보행자 겹침 2건을 정리했습니다. 사건별 프레임 범위와 판정은 [관찰 일지](study/results/events.csv)에 있습니다.

```bash
python -m unittest discover -s tests -v
python -m study.measure
python -m study.features
```

동봉한 평가 영상으로 측정할 수 있습니다. 입력 재생성은 `python -m study.scenes`, 데모 재생성은 `python -m study.demo`를 사용합니다. 실사 영상 출처, 해시와 판독 재현 명령은 [보행자 사례](docs/real-video.md)에 있습니다.
