"""
Watch a folder for new video files and run face recognition on each one as
it appears.

Trains the KNN classifier once at startup, then polls TEST_DIR every
POLL_INTERVAL_SECONDS for new video files, extracting frames from each and
running recognition on them (see `media_processing.process_video`).

While running, type `u` and press Enter at any time to cluster the
accumulated "unknown" face crops in UNKNOWN_FACES_DIR by identity (see
`unknown_face_clustering.process_unknown_faces`).

Usage
-----
    python run_folder_watcher.py

Press Ctrl+C to stop.
"""

import os
import threading
import time

from face_recognition_knn import train
from media_processing import process_video
from unknown_face_clustering import process_unknown_faces

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_DIR = "knn_examples/train"
TEST_DIR = "knn_examples/test"
UNKNOWN_FACES_DIR = "knn_examples/train_unknown"
MODEL_PATH = "trained_knn_model.clf"
N_NEIGHBORS = 2
LOG_PATH = "usuarios.txt"

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")
FRAME_STRIDE = 5  # keep every 5th frame; see media_processing.split_video_into_frames
POLL_INTERVAL_SECONDS = 15


def watch_for_unknown_face_trigger(unknown_faces_dir: str) -> None:
    """Background thread: type 'u' + Enter at any time to cluster unknown faces.

    The original script used the `keyboard` library to listen for a global
    key press. `keyboard` needs root privileges to read raw input events on
    Linux and special permissions on macOS, which makes it a poor fit for a
    script someone else might just try to run. Reading a line from stdin in
    a background thread needs no special privileges and works the same way
    everywhere.
    """
    while True:
        command = input().strip().lower()
        if command == "u":
            print("Processing unknown faces...")
            n_identities = process_unknown_faces(unknown_faces_dir)
            print(f"Unknown face processing complete: grouped into {n_identities} identities.")


def main() -> None:
    print("Training KNN classifier...")
    classifier = train(TRAIN_DIR, model_save_path=MODEL_PATH, n_neighbors=N_NEIGHBORS)
    print("Training complete!")

    os.makedirs(TEST_DIR, exist_ok=True)
    os.makedirs(UNKNOWN_FACES_DIR, exist_ok=True)

    trigger_thread = threading.Thread(
        target=watch_for_unknown_face_trigger, args=(UNKNOWN_FACES_DIR,), daemon=True
    )
    trigger_thread.start()
    print("Type 'u' and press Enter at any time to cluster unknown faces. Ctrl+C to stop.")

    processed_videos = set()
    run_count = 0

    try:
        while True:
            current_videos = {f for f in os.listdir(TEST_DIR) if f.lower().endswith(VIDEO_EXTENSIONS)}
            new_videos = current_videos - processed_videos

            if new_videos:
                for video in new_videos:
                    print(f"Processing new video: {video}")
                    video_path = os.path.join(TEST_DIR, video)
                    output_folder = os.path.join(TEST_DIR, f"rec_{run_count}")
                    os.makedirs(output_folder, exist_ok=True)

                    process_video(
                        video_path,
                        output_folder,
                        classifier,
                        unknown_faces_dir=UNKNOWN_FACES_DIR,
                        log_path=LOG_PATH,
                        frame_stride=FRAME_STRIDE,
                    )

                    processed_videos.add(video)
                    run_count += 1
            else:
                print("No new video files found.")

            time.sleep(POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
