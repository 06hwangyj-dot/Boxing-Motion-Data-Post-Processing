import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from glob import glob
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser


# 1. 기본 설정 (Configuration)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed_window_comparison")

os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30
WINDOW_LENGTHS = [5, 7, 9]
POLYORDER = 2

# BlazePose 관절 번호
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_FOOT = 31
RIGHT_FOOT = 32


# 2. 원본 데이터 불러오기 (Load Raw Keypoints)

def load_raw_keypoints(npz_path):

    with np.load(npz_path, allow_pickle=True) as file:
        data = file["data"]

    if data.size == 0:
        raise ValueError("원본 데이터가 비어 있습니다.")

    df = pd.DataFrame(
        data,
        columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )

    pts_seq = []
    frame_ids = []

    for f, group in df.groupby("frame"):

        group = group.sort_values("landmark")
        pts = group[["x", "y", "z"]].values

        if pts.shape != (33, 3):
            continue

        if not np.array_equal(group["landmark"].values, np.arange(33)):
            continue

        pts_seq.append(pts)
        frame_ids.append(f)

    if not pts_seq:
        raise ValueError("유효한 프레임이 없습니다.")

    # 데이터 구조: (T, 33, 3)
    seq = np.array(pts_seq, dtype=np.float32)

    if not np.isfinite(seq).all():
        raise ValueError("유효하지 않은 관절 좌표가 있습니다.")

    if not np.all(np.diff(frame_ids) == 1):
        raise ValueError("누락된 프레임이 있습니다.")

    if len(seq) < max(WINDOW_LENGTHS):
        raise ValueError("비교 실험에 필요한 프레임 수가 부족합니다.")

    return seq


# 3. 높이 보정 (Height Adjustment)

def create_height_corrected_target(raw_seq):

    seq = raw_seq.copy()

    # 양쪽 발끝 중 낮은 Y좌표를 지면 기준으로 설정
    foot_y = np.minimum(
        seq[:, LEFT_FOOT, 1],
        seq[:, RIGHT_FOOT, 1]
    )

    # 전체 관절의 Y좌표 보정
    seq[:, :, 1] -= foot_y[:, None]

    return seq


# 4. 관절 좌표 평활화 (Savitzky-Golay Filter)

def apply_savgol_filter(raw_seq, window_length):

    if window_length % 2 == 0:
        raise ValueError("Window Length는 홀수여야 합니다.")

    if window_length <= POLYORDER:
        raise ValueError("Window Length가 너무 작습니다.")

    if len(raw_seq) < window_length:
        raise ValueError("프레임 수가 부족합니다.")

    # 시간축(axis=0)을 기준으로 관절 좌표 평활화
    processed_seq = savgol_filter(
        raw_seq,
        window_length=window_length,
        polyorder=POLYORDER,
        axis=0,
        mode="interp"
    )

    return processed_seq.astype(np.float32)


# 5. 후처리 비교 실험 (Post-Processing)

def create_processed_motions(raw_seq):

    motions = {
        "raw": raw_seq,
        "height": create_height_corrected_target(raw_seq)
    }

    # SG Filter 적용: Window 5, 7, 9
    for window in WINDOW_LENGTHS:
        motions[f"savgol_w{window}"] = apply_savgol_filter(
            raw_seq, window
        )

    # 결합 후처리: SG Filter 적용 후 높이 보정
    for window in WINDOW_LENGTHS:
        motions[f"combined_w{window}"] = create_height_corrected_target(
            motions[f"savgol_w{window}"]
        )

    return motions


# 6. Unity용 CSV 저장 (CSV Export)

def export_unity_csv(motion, output_path):

    T, n_landmarks, _ = motion.shape
    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t, landmark,
                float(x), float(y), float(z), 1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )

    df.to_csv(output_path, index=False, encoding="utf-8")


# 7. 평균 Jerk 계산 (Mean Jerk)

def calculate_jerk(motion):

    if len(motion) < 4:
        return np.nan

    motion = motion.astype(np.float64)

    # 위치의 3차 차분
    jerk = np.diff(motion, n=3, axis=0) * FPS ** 3

    # 관절별 Jerk 벡터 크기의 평균
    magnitude = np.linalg.norm(jerk, axis=2)

    return float(np.mean(magnitude))


# 8. 최대 손목 속도 계산 (Maximum Wrist Speed)

def calculate_max_wrist_speed(motion):

    if len(motion) < 2:
        return np.nan

    wrists = motion[:, [LEFT_WRIST, RIGHT_WRIST], :]

    # 위치의 1차 차분
    velocity = np.diff(wrists, axis=0) * FPS

    speed = np.linalg.norm(velocity, axis=2)

    return float(np.max(speed))


# 9. 정량적 평가 (Quantitative Evaluation)

def evaluate_motion(motions, base):

    raw_jerk = calculate_jerk(motions["raw"])
    raw_speed = calculate_max_wrist_speed(motions["raw"])

    rows = []

    for name, motion in motions.items():

        jerk = calculate_jerk(motion)
        speed = calculate_max_wrist_speed(motion)

        jerk_reduction = np.nan
        speed_retention = np.nan

        # 원본 대비 Jerk 감소율
        if np.isfinite(raw_jerk) and raw_jerk > 0:
            jerk_reduction = (raw_jerk - jerk) / raw_jerk * 100

        # 원본 대비 최대 손목 속도 유지율
        if np.isfinite(raw_speed) and raw_speed > 0:
            speed_retention = speed / raw_speed * 100

        rows.append({
            "Method": name,
            "Mean_Jerk": jerk,
            "Jerk_Reduction_Percent": jerk_reduction,
            "Max_Wrist_Speed": speed,
            "Speed_Retention_Percent": speed_retention
        })

    df = pd.DataFrame(rows)

    print("\n========== 정량적 평가 (Evaluation) ==========")
    print(df.round(4).to_string(index=False))

    output_path = os.path.join(OUT_DIR, f"{base}_evaluation.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")

    return df


# 10. 그래프 저장 (Save Graph)

def save_graph(fig, filename):

    fig.tight_layout()

    output_path = os.path.join(OUT_DIR, filename)

    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"그래프 저장 완료: {filename}")


# 11. Jerk 및 속도 유지율 비교 (Metric Comparison)

def plot_metric_comparison(df, base, metric, title, ylabel, filename):

    fig, ax = plt.subplots(figsize=(13, 6))

    colors = [
        "gray", "orange",
        "#93C5FD", "#60A5FA", "#2563EB",
        "#86EFAC", "#22C55E", "#15803D"
    ]

    bars = ax.bar(df["Method"], df[metric], color=colors)

    for bar, value in zip(bars, df[metric]):

        if not np.isfinite(value):
            continue

        label = f"{value:.2f}"

        if metric == "Speed_Retention_Percent":
            label += "%"

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            label,
            ha="center",
            va="bottom"
        )

    if metric == "Speed_Retention_Percent":
        ax.axhline(
            y=100,
            color="gray",
            linestyle="--",
            label="Raw Data"
        )
        ax.legend()

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)

    save_graph(fig, f"{base}_{filename}.png")


# 12. Window Length 비교 (Parameter Comparison)

def plot_window_comparison(df, base):

    names = [f"combined_w{w}" for w in WINDOW_LENGTHS]
    result = df.set_index("Method").loc[names]

    jerk_reduction = result["Jerk_Reduction_Percent"].values
    speed_retention = result["Speed_Retention_Percent"].values

    x = np.arange(len(WINDOW_LENGTHS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2, jerk_reduction, width,
        label="Jerk Reduction", color="blue"
    )

    bars2 = ax.bar(
        x + width / 2, speed_retention, width,
        label="Speed Retention", color="green"
    )

    for bars in [bars1, bars2]:
        for bar in bars:

            value = bar.get_height()

            if not np.isfinite(value):
                continue

            ax.annotate(
                f"{value:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3 if value >= 0 else -3),
                textcoords="offset points",
                ha="center",
                va="bottom" if value >= 0 else "top"
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"Window {w}" for w in WINDOW_LENGTHS])
    ax.axhline(y=0, color="gray", linewidth=1)

    ax.set_title(
        "Combined Post-Processing\n"
        "Jerk Reduction vs. Speed Retention"
    )

    ax.set_ylabel("Percentage (%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    save_graph(fig, f"{base}_window_comparison.png")


# 13. 손목 좌표 비교 (Wrist Coordinate Comparison)

def plot_coordinate_comparison(motions, base, window):

    selected = {
        "Raw Data": motions["raw"],
        "Height Adjustment": motions["height"],
        "SG Filter": motions[f"savgol_w{window}"],
        "SG + Height": motions[f"combined_w{window}"]
    }

    colors = ["gray", "orange", "blue", "green"]
    frames = np.arange(len(motions["raw"]))

    joints = [
        (LEFT_WRIST, "Left Wrist"),
        (RIGHT_WRIST, "Right Wrist")
    ]

    coordinates = ["X", "Y", "Z"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    for row, (joint, name) in enumerate(joints):
        for col in range(3):

            ax = axes[row, col]

            for (label, motion), color in zip(selected.items(), colors):

                ax.plot(
                    frames,
                    motion[:, joint, col],
                    label=label,
                    color=color,
                    linewidth=1.2,
                    alpha=0.8
                )

            ax.set_title(f"{name} - {coordinates[col]}")
            ax.set_xlabel("Frame")
            ax.set_ylabel("Coordinate")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

    fig.suptitle(
        f"Motion Data Comparison\n"
        f"Window={window}, Polyorder={POLYORDER}"
    )

    save_graph(fig, f"{base}_coordinates_w{window}.png")


# 14. 모션 시각화 (Visualization)

def visualize_motion(processed_files):

    print("\n========== 영상 선택 (Select Video) ==========")

    for i, name in enumerate(processed_files):
        print(f"{i + 1}. {name}")

    try:
        index = int(input("영상 번호 (Video Number): ")) - 1

    except ValueError:
        print("올바른 번호를 입력해 주세요.")
        return

    if not 0 <= index < len(processed_files):
        print("존재하지 않는 영상 번호입니다.")
        return

    base = processed_files[index]

    methods = [
        ("raw", "원본 데이터 (Raw Data)"),
        ("height", "높이 보정 (Height Adjustment)"),

        ("savgol_w5", "SG 필터 (SG Filter, Window 5)"),
        ("savgol_w7", "SG 필터 (SG Filter, Window 7)"),
        ("savgol_w9", "SG 필터 (SG Filter, Window 9)"),

        ("combined_w5", "결합 후처리 (Combined, Window 5)"),
        ("combined_w7", "결합 후처리 (Combined, Window 7)"),
        ("combined_w9", "결합 후처리 (Combined, Window 9)")
    ]

    print("\n===== 후처리 방식 선택 (Post-Processing) =====")

    for i, (method, name) in enumerate(methods):
        print(f"{i + 1}. {name}")

    try:
        index = int(input("번호 입력 (Select Number): ")) - 1

    except ValueError:
        print("올바른 번호를 입력해 주세요.")
        return

    if not 0 <= index < len(methods):
        print("존재하지 않는 후처리 방식입니다.")
        return

    method, name = methods[index]

    motion_path = os.path.join(OUT_DIR, f"{base}_{method}.npy")
    motion = np.load(motion_path)

    print("\n========== 모션 시각화 (Visualization) ==========")
    print(f"선택한 방식: {name}")
    print(f"데이터 구조 (Motion Shape): {motion.shape}")

    vis = PoseViser(fps=FPS)
    vis.play_sequence(motion)


# 15. 메인 함수 (Main)

def main():

    print("=" * 50)
    print("Assignment 3 - 3D Motion Data Post-Processing")
    print("Savitzky-Golay Filter + Height Adjustment")
    print("=" * 50)

    paths = sorted(
        glob(
            os.path.join(RAW_KEYPOINTS_DIR, "**", "*.npz"),
            recursive=True
        )
    )

    print(f"원본 데이터 파일 수: {len(paths)}")

    if not paths:
        print("NPZ 파일이 없습니다.")
        print(f"확인할 폴더: {RAW_KEYPOINTS_DIR}")
        return

    processed_files = []

    for path in paths:

        relative_path = os.path.relpath(path, RAW_KEYPOINTS_DIR)
        base = os.path.splitext(relative_path)[0].replace(os.sep, "__")

        print(f"\n후처리 진행 중 (Processing): {base}")

        try:
            raw_seq = load_raw_keypoints(path)

        except (ValueError, OSError, KeyError) as e:
            print(f"파일 처리 실패: {base} - {e}")
            continue

        # 총 8가지 후처리 결과 생성
        motions = create_processed_motions(raw_seq)

        # NPY 및 Unity CSV 저장
        for name, motion in motions.items():

            npy_path = os.path.join(OUT_DIR, f"{base}_{name}.npy")
            csv_path = os.path.join(OUT_DIR, f"{base}_{name}.csv")

            np.save(npy_path, motion)
            export_unity_csv(motion, csv_path)

        # 정량적 평가
        result_df = evaluate_motion(motions, base)

        # 평균 Jerk 비교 그래프
        plot_metric_comparison(
            result_df, base,
            "Mean_Jerk",
            "Mean Jerk Comparison",
            "Mean Jerk",
            "jerk_comparison"
        )

        # 최대 손목 속도 유지율 비교 그래프
        plot_metric_comparison(
            result_df, base,
            "Speed_Retention_Percent",
            "Maximum Wrist Speed Retention",
            "Speed Retention (%)",
            "speed_comparison"
        )

        # Window Length 비교 그래프
        plot_window_comparison(result_df, base)

        # 손목 XYZ 좌표 비교 그래프
        for window in WINDOW_LENGTHS:
            plot_coordinate_comparison(motions, base, window)

        processed_files.append(base)

    print("\n모든 데이터 후처리 완료 (Processing Complete)")

    if not processed_files:
        print("시각화할 데이터가 없습니다.")
        return

    visualize_motion(processed_files)


if __name__ == "__main__":
    main()