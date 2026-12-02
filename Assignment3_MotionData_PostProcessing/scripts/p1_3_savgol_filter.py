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


# ==========================================
# 1. Configuration
# ==========================================

RAW_KEYPOINTS_DIR = os.path.join(
    ROOT, "data", "raw_keypoints"
)

OUT_DIR = os.path.join(
    ROOT, "data", "processed_savgol"
)

os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30

# Savitzky-Golay Filter parameters
WINDOW_LENGTH = 9
POLYORDER = 2


# ==========================================
# 2. Load Raw Keypoints
# ==========================================

def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T, 33, 3)."""

    with np.load(npz_path, allow_pickle=True) as file:
        data = file["data"]

    if data.size == 0:
        raise ValueError("Empty keypoint data.")

    df = pd.DataFrame(
        data,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    pts_seq = []

    for f, group in df.groupby("frame"):

        group = group.sort_values("landmark")

        pts = group[["x", "y", "z"]].values

        if pts.shape != (33, 3):
            continue

        pts_seq.append(pts)

    if not pts_seq:
        raise ValueError("No valid pose frames.")

    seq = np.array(pts_seq, dtype=np.float32)

    if not np.isfinite(seq).all():
        raise ValueError("Invalid keypoint coordinates.")

    return seq


# ==========================================
# 3. Savitzky-Golay Filter
# ==========================================

def apply_savgol_filter(raw_seq):

    T = len(raw_seq)

    window = min(WINDOW_LENGTH, T)

    # 홀수 프레임으로 설정
    if window % 2 == 0:
        window -= 1

    # 프레임 수가 부족하면 원본 반환
    if window <= POLYORDER:
        print("Not enough frames for SG Filter.")
        return raw_seq.copy()

    # 시간축을 기준으로 필터 적용
    processed_seq = savgol_filter(
        raw_seq,
        window_length=window,
        polyorder=POLYORDER,
        axis=0,
        mode="interp"
    )

    return processed_seq.astype(np.float32)


# ==========================================
# 4. Unity CSV Export
# ==========================================

def export_unity_csv(motion, output_path):

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")


# ==========================================
# 5. Jerk Evaluation
# ==========================================

def calculate_jerk(motion):

    if len(motion) < 4:
        return np.nan

    # 시간에 따른 위치의 3차 차분
    jerk = np.diff(
        motion,
        n=3,
        axis=0
    ) * FPS ** 3

    jerk_magnitude = np.linalg.norm(
        jerk,
        axis=2
    )

    return float(np.mean(jerk_magnitude))


def evaluate_motion(raw_seq, processed_seq):

    raw_jerk = calculate_jerk(raw_seq)
    processed_jerk = calculate_jerk(processed_seq)

    print("\n========== Evaluation ==========")

    print(f"Raw Jerk: {raw_jerk:.6f}")

    print(
        f"Processed Jerk: {processed_jerk:.6f}"
    )

    if np.isfinite(raw_jerk) and raw_jerk > 0:

        reduction = (
            (raw_jerk - processed_jerk)
            / raw_jerk
        ) * 100

        print(
            f"Jerk Reduction: {reduction:.2f}%"
        )

    print("================================")


# ==========================================
# 6. Wrist Coordinate Comparison
# ==========================================

def plot_comparison(raw_seq, processed_seq, base):

    # BlazePose wrist landmarks
    LEFT_WRIST = 15
    RIGHT_WRIST = 16

    frames = np.arange(len(raw_seq))

    fig, axes = plt.subplots(
        2, 3,
        figsize=(15, 7)
    )

    joint_list = [
        (LEFT_WRIST, "Left Wrist"),
        (RIGHT_WRIST, "Right Wrist")
    ]

    coordinate_names = ["X", "Y", "Z"]

    for row, (joint, joint_name) in enumerate(joint_list):

        for col in range(3):

            ax = axes[row, col]

            ax.plot(
                frames,
                raw_seq[:, joint, col],
                label="Raw Data",
                color="gray",
                alpha=0.7
            )

            ax.plot(
                frames,
                processed_seq[:, joint, col],
                label="SG Filter",
                color="blue",
                linewidth=1.5
            )

            ax.set_title(
                f"{joint_name} - {coordinate_names[col]}"
            )

            ax.set_xlabel("Frame")
            ax.set_ylabel("Coordinate")
            ax.legend()
            ax.grid(alpha=0.3)

    fig.suptitle(
        f"Savitzky-Golay Filter Comparison\n"
        f"Window={WINDOW_LENGTH}, "
        f"Polyorder={POLYORDER}"
    )

    plt.tight_layout()

    graph_path = os.path.join(
        OUT_DIR,
        f"{base}_comparison.png"
    )

    plt.savefig(
        graph_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Comparison graph saved: {graph_path}")


# ==========================================
# 7. Main
# ==========================================

def main():

    paths = sorted(
        glob(os.path.join(
            RAW_KEYPOINTS_DIR,
            "**",
            "*.npz"
        ), recursive=True)
    )

    print(f"Found {len(paths)} raw keypoint files")

    if not paths:
        print("No NPZ files found.")
        print(f"Check folder: {RAW_KEYPOINTS_DIR}")
        return

    processed_files = []

    for path in paths:

        relative_path = os.path.relpath(
            path,
            RAW_KEYPOINTS_DIR
        )

        base = os.path.splitext(
            relative_path
        )[0]

        base = base.replace(os.sep, "__")

        print(f"\nProcessing: {base}")

        # 1. Load Raw Data
        try:
            raw_seq = load_raw_keypoints(path)

        except (ValueError, OSError, KeyError) as e:
            print(f"Skipped: {base} - {e}")
            continue

        # 2. Save Raw Data
        raw_out_path = os.path.join(
            OUT_DIR,
            f"{base}_raw.npy"
        )

        np.save(raw_out_path, raw_seq)

        print(f"Saved raw: {raw_out_path}")

        # 3. Apply Savitzky-Golay Filter
        processed_seq = apply_savgol_filter(
            raw_seq
        )

        # 4. Save Processed Data
        processed_out_path = os.path.join(
            OUT_DIR,
            f"{base}_savgol.npy"
        )

        np.save(
            processed_out_path,
            processed_seq
        )

        print(
            f"Saved processed: {processed_out_path}"
        )

        # 5. Export Unity CSV
        output_path = os.path.join(
            OUT_DIR,
            f"{base}_savgol.csv"
        )

        export_unity_csv(
            processed_seq,
            output_path
        )

        # 6. Evaluate Motion
        evaluate_motion(
            raw_seq,
            processed_seq
        )

        # 7. Save Comparison Graph
        plot_comparison(
            raw_seq,
            processed_seq,
            base
        )

        processed_files.append(base)

    print("\nDone processing all keypoint files.")

    if not processed_files:
        print("No valid motion data to visualize.")
        return

    # 8. Select Video
    print("\nSelect video:")

    for i, name in enumerate(processed_files):
        print(f"{i + 1}. {name}")

    try:
        video_index = int(
            input("Video number: ")
        ) - 1

    except ValueError:
        print("Invalid input.")
        return

    if not 0 <= video_index < len(processed_files):
        print("Invalid video number.")
        return

    base = processed_files[video_index]

    # 9. Select Visualization
    print("\n1. Raw Data")
    print("2. Savitzky-Golay Filtered Data")

    choice = input(
        "Select visualization: "
    ).strip()

    if choice == "1":

        motion_path = os.path.join(
            OUT_DIR,
            f"{base}_raw.npy"
        )

        print("Visualizing Raw Data")

    elif choice == "2":

        motion_path = os.path.join(
            OUT_DIR,
            f"{base}_savgol.npy"
        )

        print("Visualizing SG Filtered Data")

    else:
        print("Invalid input.")
        return

    motion = np.load(motion_path)

    print(f"Motion shape: {motion.shape}")

    vis = PoseViser(fps=FPS)
    vis.play_sequence(motion)


if __name__ == "__main__":
    main()