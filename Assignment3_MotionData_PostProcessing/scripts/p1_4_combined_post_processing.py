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
    ROOT, "data", "processed_combined"
)

os.makedirs(OUT_DIR, exist_ok=True)

FPS = 30
WINDOW_LENGTH = 9
POLYORDER = 2

LEFT_WRIST = 15
RIGHT_WRIST = 16

LEFT_FOOT = 31
RIGHT_FOOT = 32


# ==========================================
# 2. Load Raw Keypoints
# ==========================================

def load_raw_keypoints(npz_path):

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
    frame_ids = []

    for f, group in df.groupby("frame"):

        group = group.sort_values("landmark")

        pts = group[["x", "y", "z"]].values

        if pts.shape != (33, 3):
            continue

        if not np.array_equal(
            group["landmark"].values,
            np.arange(33)
        ):
            continue

        pts_seq.append(pts)
        frame_ids.append(f)

    if not pts_seq:
        raise ValueError("No valid pose frames.")

    seq = np.array(
        pts_seq,
        dtype=np.float32
    )

    if not np.isfinite(seq).all():
        raise ValueError("Invalid coordinates.")

    if len(frame_ids) > 1:
        if not np.all(np.diff(frame_ids) == 1):
            raise ValueError(
                "Missing frames detected. "
                "Interpolate missing frames first."
            )

    return seq


# ==========================================
# 3. Height Adjustment
# ==========================================

def create_height_corrected_target(raw_seq):

    seq = raw_seq.copy()

    foot_y = np.minimum(
        seq[:, LEFT_FOOT, 1],
        seq[:, RIGHT_FOOT, 1]
    )

    seq[:, :, 1] -= foot_y[:, None]

    return seq


# ==========================================
# 4. Savitzky-Golay Filter
# ==========================================

def apply_savgol_filter(raw_seq):

    T = len(raw_seq)

    window = min(WINDOW_LENGTH, T)

    if window % 2 == 0:
        window -= 1

    if window <= POLYORDER:
        print("Not enough frames for SG Filter.")
        return raw_seq.copy()

    processed_seq = savgol_filter(
        raw_seq,
        window_length=window,
        polyorder=POLYORDER,
        axis=0,
        mode="interp"
    )

    return processed_seq.astype(np.float32)


# ==========================================
# 5. Combined Post-Processing
# ==========================================

def apply_combined_filter(raw_seq):

    # First: Motion smoothing
    smoothed_seq = apply_savgol_filter(
        raw_seq
    )

    # Second: Height adjustment
    combined_seq = create_height_corrected_target(
        smoothed_seq
    )

    return combined_seq


# ==========================================
# 6. Export Unity CSV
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

    print(f"CSV saved: {output_path}")


# ==========================================
# 7. Evaluation Metrics
# ==========================================

def calculate_jerk(motion):

    if len(motion) < 4:
        return np.nan

    jerk = np.diff(
        motion.astype(np.float64),
        n=3,
        axis=0
    ) * FPS ** 3

    magnitude = np.linalg.norm(
        jerk,
        axis=2
    )

    return float(np.mean(magnitude))


def calculate_max_wrist_speed(motion):

    if len(motion) < 2:
        return np.nan

    wrists = motion[:, [
        LEFT_WRIST,
        RIGHT_WRIST
    ], :]

    velocity = np.diff(
        wrists,
        axis=0
    ) * FPS

    speed = np.linalg.norm(
        velocity,
        axis=2
    )

    return float(np.max(speed))


def evaluate_motion(motions, base):

    raw_jerk = calculate_jerk(
        motions["raw"]
    )

    raw_speed = calculate_max_wrist_speed(
        motions["raw"]
    )

    rows = []

    print("\n========== Evaluation ==========")

    for name, motion in motions.items():

        jerk = calculate_jerk(motion)

        speed = calculate_max_wrist_speed(
            motion
        )

        jerk_reduction = np.nan
        speed_retention = np.nan

        if np.isfinite(raw_jerk) and raw_jerk > 0:

            jerk_reduction = (
                (raw_jerk - jerk)
                / raw_jerk
            ) * 100

        if np.isfinite(raw_speed) and raw_speed > 0:

            speed_retention = (
                speed / raw_speed
            ) * 100

        rows.append({
            "Method": name,
            "Mean_Jerk": jerk,
            "Jerk_Reduction_Percent": jerk_reduction,
            "Max_Wrist_Speed": speed,
            "Speed_Retention_Percent": speed_retention
        })

    df = pd.DataFrame(rows)

    print(
        df.round(4).to_string(index=False)
    )

    output_path = os.path.join(
        OUT_DIR,
        f"{base}_evaluation.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"\nEvaluation saved: {output_path}")


# ==========================================
# 8. Coordinate Comparison Graph
# ==========================================

def plot_comparison(motions, base):

    labels = {
        "raw": "Raw Data",
        "height": "Height Adjustment",
        "savgol": "SG Filter",
        "combined": "SG + Height"
    }

    colors = {
        "raw": "gray",
        "height": "orange",
        "savgol": "blue",
        "combined": "green"
    }

    frames = np.arange(
        len(motions["raw"])
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(16, 8)
    )

    joints = [
        (LEFT_WRIST, "Left Wrist"),
        (RIGHT_WRIST, "Right Wrist")
    ]

    coordinates = ["X", "Y", "Z"]

    for row, (joint, joint_name) in enumerate(joints):

        for col in range(3):

            ax = axes[row, col]

            for name, motion in motions.items():

                ax.plot(
                    frames,
                    motion[:, joint, col],
                    label=labels[name],
                    color=colors[name],
                    linewidth=1.2,
                    alpha=0.8
                )

            ax.set_title(
                f"{joint_name} - {coordinates[col]}"
            )

            ax.set_xlabel("Frame")
            ax.set_ylabel("Coordinate")

            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)

    fig.suptitle(
        f"Motion Data Comparison\n"
        f"Window={WINDOW_LENGTH}, "
        f"Polyorder={POLYORDER}"
    )

    plt.tight_layout()

    output_path = os.path.join(
        OUT_DIR,
        f"{base}_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Graph saved: {output_path}")


# ==========================================
# 9. Jerk Comparison Graph
# ==========================================

def plot_jerk_comparison(motions, base):

    labels = [
        "Raw",
        "Height",
        "SG Filter",
        "Combined"
    ]

    values = [
        calculate_jerk(motion)
        for motion in motions.values()
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    bars = ax.bar(
        labels,
        values,
        color=[
            "gray",
            "orange",
            "blue",
            "green"
        ]
    )

    for bar, value in zip(bars, values):

        if np.isfinite(value):

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom"
            )

    ax.set_title("Mean Jerk Comparison")
    ax.set_ylabel("Mean Jerk")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    output_path = os.path.join(
        OUT_DIR,
        f"{base}_jerk.png"
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Jerk graph saved: {output_path}")


# ==========================================
# 10. Main
# ==========================================

def main():

    paths = sorted(
        glob(
            os.path.join(
                RAW_KEYPOINTS_DIR,
                "**",
                "*.npz"
            ),
            recursive=True
        )
    )

    print(f"Found {len(paths)} raw keypoint files")

    if not paths:
        print("No NPZ files found.")
        return

    processed_files = []

    for path in paths:

        relative_path = os.path.relpath(
            path,
            RAW_KEYPOINTS_DIR
        )

        base = os.path.splitext(
            relative_path
        )[0].replace(os.sep, "__")

        print(f"\nProcessing: {base}")

        try:
            raw_seq = load_raw_keypoints(path)

        except (ValueError, OSError, KeyError) as e:

            print(f"Skipped: {base} - {e}")
            continue

        # Four comparison conditions

        height_seq = create_height_corrected_target(
            raw_seq
        )

        savgol_seq = apply_savgol_filter(
            raw_seq
        )

        combined_seq = apply_combined_filter(
            raw_seq
        )

        motions = {
            "raw": raw_seq,
            "height": height_seq,
            "savgol": savgol_seq,
            "combined": combined_seq
        }

        # Save NPY and CSV

        for name, motion in motions.items():

            npy_path = os.path.join(
                OUT_DIR,
                f"{base}_{name}.npy"
            )

            np.save(npy_path, motion)

            csv_path = os.path.join(
                OUT_DIR,
                f"{base}_{name}.csv"
            )

            export_unity_csv(
                motion,
                csv_path
            )

        # Evaluation

        evaluate_motion(
            motions,
            base
        )

        plot_comparison(
            motions,
            base
        )

        plot_jerk_comparison(
            motions,
            base
        )

        processed_files.append(base)

    print("\nDone processing all files.")

    if not processed_files:
        print("No valid motion data.")
        return

    # Select video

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

    # Select method

    print("\n1. Raw Data")
    print("2. Height Adjustment")
    print("3. Savitzky-Golay Filter")
    print("4. SG Filter + Height Adjustment")

    choice = input(
        "Select visualization: "
    ).strip()

    methods = {
        "1": "raw",
        "2": "height",
        "3": "savgol",
        "4": "combined"
    }

    if choice not in methods:

        print("Invalid input.")
        return

    method = methods[choice]

    motion_path = os.path.join(
        OUT_DIR,
        f"{base}_{method}.npy"
    )

    motion = np.load(motion_path)

    print(f"Visualizing: {method}")
    print(f"Motion shape: {motion.shape}")

    vis = PoseViser(fps=FPS)

    vis.play_sequence(motion)


if __name__ == "__main__":
    main()