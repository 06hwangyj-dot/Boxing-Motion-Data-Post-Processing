# Boxing Motion Data Post-Processing

## 1. Project Overview (프로젝트 개요)
AI & Machine Learning — Assignment 3
Savitzky–Golay Filter와 높이 보정을 활용한 권투 3D 모션 데이터 품질 개선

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
- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- Viser

## 6. How to Run (실행 방법)
1. 저장소를 다운로드한 후 필요한 라이브러리를 설치한다.
pip install numpy pandas scipy matplotlib viser

2. 프로젝트 폴더로 이동한다.
cd Assignment3_3DMotionData_PostProcessing

3. 최종 후처리 코드를 실행한다.
python scripts/p1_5_window_comparison.py

영상 번호와 후처리 방식 번호를 선택한 후 Viser에서 결과를 확인한다.
최종 선정한 결합 후처리 방식은 6번이다.

## 7. Limitations (한계점)
- 과도한 평활화에 따른 빠른 동작 특징 손실 가능성
- 관절 추정 오류에 대한 근본적인 해결의 어려움
- 단일 영상 기반 평가에 따른 일반화의 한계
- 실제 동작 분류 성능에 대한 추가 검증 필요



후처리된 3D 모션 데이터를 기말 프로젝트의 Boxing Action Recognition 모델에 활용할 예정이다.# Boxing-Motion-Data-Post-Processing
3D Motion Data Post-Processing for Boxing Action Recognition using Savitzky–Golay Filter and Height Adjustment.
