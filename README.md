# Boxing Motion Data Post-Processing

## 1. Project Overview (프로젝트 개요)

AI & Machine Learning — Assignment 3

Savitzky–Golay Filter와 높이 보정을 활용한 권투 3D 모션 데이터 품질 개선 프로젝트이다.

## 2. Post-Processing (후처리 기법)

- Height Adjustment: 발끝 기준 높이 보정
- Savitzky–Golay Filter: 시간축을 기준으로 관절 좌표 평활화
- Combined Post-Processing: SG Filter와 높이 보정 결합

## 3. Experiment (비교 실험)

- Frames: 452
- Landmarks: 33
- Data Shape: (452, 33, 3)
- Window Length: 5, 7, 9
- Polynomial Order: 2
- Evaluation Metrics: Mean Jerk, Maximum Wrist Speed Retention

## 4. Results (실험 결과)

| Window Length | Jerk Reduction | Speed Retention |
|---|---:|---:|
| 5 | 55.24% | 61.76% |
| 7 | 72.96% | 44.08% |
| 9 | 80.06% | 36.11% |

빠른 권투 동작의 특징을 상대적으로 많이 보존하기 위해 Window Length 5와 Polynomial Order 2를 최종 후처리 설정으로 선정하였다.

## 5. Requirements (실행 환경)

- Python 3.11 (Recommended)
- NumPy
- Pandas
- SciPy
- Matplotlib
- Viser

영상 다운로드 및 관절 좌표 추출 시 추가 라이브러리:

- OpenCV
- MediaPipe
- pytubefix

## 6. Installation (설치 방법)

### Step 1. Download Repository

GitHub의 Code → Download ZIP을 선택하여 다운로드한 후 압축을 해제한다.

VS Code에서 requirements.txt가 포함된 저장소 폴더를 연다.

### Step 2. Install Python

Python 3.11 설치를 권장한다.

https://www.python.org/downloads/

### Step 3. Create Virtual Environment

Windows PowerShell 기준:

```powershell
py -3.11 -m venv .venv
```

### Step 4. Install Dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Step 5. Select Python Interpreter

VS Code에서 Ctrl + Shift + P를 누른 후 Python: Select Interpreter를 선택한다.

생성한 .venv의 Python 인터프리터를 선택한다.

## 7. How to Run (실행 방법)

### 7.1. Post-Processing Comparison

저장소 최상위 폴더에서 다음 명령어를 실행한다.

```powershell
.\.venv\Scripts\python.exe Assignment3_3DMotionData_PostProcessing/scripts/p1_5_window_comparison.py
```

영상 번호와 후처리 방식 번호를 선택한 후 Viser에서 결과를 확인한다.

최종 선정한 결합 후처리 방식은 6번이다.

기존 관절 좌표 데이터(.npz)가 준비되어 있다면 영상 다운로드 및 관절 좌표 추출 과정은 생략할 수 있다.

### 7.2. Raw Keypoint Extraction (Optional)

새로운 영상에서 관절 좌표를 추출하려는 경우 추가 라이브러리를 설치한다.

```powershell
.\.venv\Scripts\python.exe -m pip install "mediapipe==0.10.21" pytubefix
```

```powershell
.\.venv\Scripts\python.exe Assignment3_3DMotionData_PostProcessing/scripts/p1_create_raw_keypoints.py
```

## 8. Troubleshooting (오류 해결)

### ModuleNotFoundError

필요한 라이브러리가 설치되지 않았거나 다른 Python 인터프리터를 사용하고 있는 경우 발생한다.

requirements.txt를 이용하여 라이브러리를 설치하고 가상환경의 Python 인터프리터를 선택한다.

### Python Version

MediaPipe의 기존 Pose API와의 호환성을 고려하여 Python 3.11 환경을 권장한다.

### uv Command Not Found

본 프로젝트는 uv 없이도 Python 가상환경과 pip를 이용하여 실행할 수 있다.

### FileNotFoundError

프로젝트 폴더 경로 및 data/raw_keypoints 내부의 NPZ 파일 존재 여부를 확인한다.

## 9. Limitations (한계점)

- 과도한 평활화에 따른 빠른 동작 특징 손실 가능성
- 관절 추정 오류에 대한 근본적인 해결의 어려움
- 단일 영상 기반 평가에 따른 일반화의 한계
- 실제 동작 분류 성능에 대한 추가 검증 필요
