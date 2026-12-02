
import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
import traceback

# -------------------------
# 1. Folder Settings
# -------------------------
ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RAW_VIDEO_DIR = os.path.join(
    ROOT, "data", "raw_videos"
)

RAW_KEYPOINT_DIR = os.path.join(
    ROOT, "data", "raw_keypoints"
)

RAW_TEST_DIR = os.path.join(
    ROOT, "data", "test_keypoints"
)

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose


# -------------------------
# 2. Download YouTube Video
# -------------------------
def download_youtube(url):

    print("1. Connecting to YouTube...", flush=True)

    yt = YouTube(url)

    # Use video ID instead of video title
    name = yt.video_id

    print("2. Video ID:", name, flush=True)

    filepath = os.path.join(
        RAW_VIDEO_DIR, f"{name}.mp4"
    )

    print("3. Finding stream...", flush=True)

    stream = yt.streams.filter(
        file_extension="mp4"
    ).first()

    if stream is None:
        raise RuntimeError("MP4 stream not found.")

    print("4. Downloading video...", flush=True)

    stream.download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )

    if not os.path.isfile(filepath):
        raise FileNotFoundError(filepath)

    print(
        f"5. Downloaded -> {filepath}",
        flush=True
    )

    return filepath, name


# -------------------------
# 3. Extract 3D Keypoints
# -------------------------
def extract_3d_keypoints(
    video_path,
    dir_path=RAW_KEYPOINT_DIR,
    name="Data"
):

    print("\n6. Opening video...", flush=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open video.")

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    print(
        f"Total video frames: {total_frames}",
        flush=True
    )

    pose_rows = []
    frame_idx = 0

    print("7. Initializing MediaPipe...", flush=True)

    try:
        with mp_pose.Pose(
            static_image_mode=False,
            model_complexity=2,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as pose_model:

            print(
                "8. Extracting 3D keypoints...",
                flush=True
            )

            while True:

                ret, frame = cap.read()

                if not ret:
                    break

                rgb = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                res = pose_model.process(rgb)

                if res.pose_world_landmarks:

                    for i, lm in enumerate(
                        res.pose_world_landmarks.landmark
                    ):

                        pose_rows.append({
                            "frame": frame_idx,
                            "landmark": i,
                            "x": lm.x,
                            "y": -lm.y,
                            "z": lm.z,
                            "visibility": lm.visibility
                        })

                frame_idx += 1

                if frame_idx % 100 == 0:
                    print(
                        f"Processing: "
                        f"{frame_idx}/{total_frames}",
                        flush=True
                    )

    finally:
        cap.release()

    # Check extracted data
    if not pose_rows:
        raise RuntimeError(
            "No pose landmarks detected."
        )

    df = pd.DataFrame(
        pose_rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # -------------------------
    # 4. Save NPZ
    # -------------------------
    os.makedirs(dir_path, exist_ok=True)

    out_path = os.path.join(
        dir_path, f"{name}.npz"
    )

    np.savez(
        out_path,
        data=df.to_numpy()
    )

    print("\n9. Extraction completed.", flush=True)

    print(
        f"Saved 3D keypoints -> {out_path}",
        flush=True
    )

    print(f"Total frames: {frame_idx}")
    print(f"Detected frames: {df['frame'].nunique()}")
    print(f"Total landmark rows: {len(df)}")
    print(f"Data shape: {df.shape}")


# -------------------------
# 5. Main
# -------------------------
def main():

    print("START MAIN", flush=True)

    url_list = [
        "https://youtube.com/shorts/vnYdHoY5BS4"
    ]

    success_count = 0

    for url in url_list:

        print("\nProcessing:", url, flush=True)

        try:

            video_path, name = download_youtube(url)

            extract_3d_keypoints(
                video_path,
                RAW_KEYPOINT_DIR,
                name
            )

            success_count += 1

        except Exception as e:

            print("\nERROR:", e, flush=True)

            traceback.print_exc()

    print(
        f"\nFinished: {success_count}/{len(url_list)}"
    )

    return 0 if success_count == len(url_list) else 1


if __name__ == "__main__":
    sys.exit(main())
