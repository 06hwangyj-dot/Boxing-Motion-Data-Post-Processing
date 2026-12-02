
import os
import sys
import numpy as np
import pandas as pd
from glob import glob

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(
    ROOT, "data", "raw_keypoints"
)

OUT_DIR = os.path.join(
    ROOT, "data", "processed"
)

os.makedirs(OUT_DIR, exist_ok=True)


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

    return np.array(pts_seq, dtype=np.float32)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T, 33, 3)
    Return height-corrected sequence.
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 양쪽 발끝 중 낮은 좌표를 지면으로 설정
    foot_y = np.minimum(
        seq[:, LEFT_FOOT, 1],
        seq[:, RIGHT_FOOT, 1]
    )

    frame_ground = foot_y[:, None]

    # 지면 기준 높이 보정
    seq[:, :, 1] -= frame_ground

    # 음수 높이 제한
    seq[:, :, 1] = np.maximum(
        seq[:, :, 1],
        0
    )

    return seq


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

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

    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


def main():

    paths = sorted(
        glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz"))
    )

    print(f"Found {len(paths)} raw keypoint files")

    # 수정 1: NPZ 파일이 없는 경우 종료
    if not paths:
        print("No NPZ files found.")
        print(f"Check folder: {RAW_KEYPOINTS_DIR}")
        return

    processed_files = []

    for path in paths:

        base = os.path.splitext(
            os.path.basename(path)
        )[0]

        print(f"\nProcessing: {base}")

        # 1. 원본 관절 좌표 불러오기
        try:
            raw_seq = load_raw_keypoints(path)
        except (ValueError, OSError, KeyError) as e:
            print(f"Skipped: {base} - {e}")
            continue

        raw_out_path = os.path.join(
            OUT_DIR,
            f"{base}_raw.npy"
        )

        np.save(raw_out_path, raw_seq)

        print(f"Saved raw → {raw_out_path}")

        # 2. 높이 보정
        target_seq = create_height_corrected_target(
            raw_seq
        )

        target_out_path = os.path.join(
            OUT_DIR,
            f"{base}_target.npy"
        )

        np.save(target_out_path, target_seq)

        print(f"Saved target → {target_out_path}")

        # 3. Unity CSV 저장
        output_path = os.path.join(
            OUT_DIR,
            f"{base}_target.csv"
        )

        export_unity_csv(
            target_seq,
            output_path
        )

        processed_files.append(base)

    print("\nDone processing all keypoint files.")

    if not processed_files:
        print("No valid motion data to visualize.")
        return

    # 4. 시각화할 영상 선택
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

    # 5. 원본 / 후처리 데이터 선택
    print("\n1. Raw Data")
    print("2. Height Corrected Data")

    choice = input("Select visualization: ").strip()

    if choice == "1":

        motion_path = os.path.join(
            OUT_DIR,
            f"{base}_raw.npy"
        )

        print("Visualizing Raw Data")

    elif choice == "2":

        motion_path = os.path.join(
            OUT_DIR,
            f"{base}_target.npy"
        )

        print("Visualizing Height Corrected Data")

    else:
        print("Invalid input.")
        return

    motion = np.load(motion_path)

    print(f"Motion shape: {motion.shape}")

    vis = PoseViser(fps=30)
    vis.play_sequence(motion)


if __name__ == "__main__":
    main()
