"""
Quick sanity-check script: run the trained classifier against a folder of
test photos and report what it recognized.

Usage
-----
    python run_batch_test.py

Trains (or reuses) the KNN classifier from TRAIN_DIR, then runs it against
every image in TEST_DIR, printing each prediction and saving a labeled copy
(`labeled_<filename>`) next to the original in TEST_DIR.
"""

from face_recognition_knn import train
from media_processing import process_image_folder

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAIN_DIR = "knn_examples/train"
TEST_DIR = "knn_examples/test/first_test"
UNKNOWN_FACES_DIR = "knn_examples/train_unknown"
MODEL_PATH = "trained_knn_model.clf"
N_NEIGHBORS = 2
LOG_PATH = "usuarios.txt"


def main() -> None:
    print("Training KNN classifier...")
    classifier = train(TRAIN_DIR, model_save_path=MODEL_PATH, n_neighbors=N_NEIGHBORS, verbose=True)
    print("Training complete!\n")

    print(f"Running recognition on every image in {TEST_DIR} ...")
    results = process_image_folder(
        TEST_DIR, classifier, unknown_faces_dir=UNKNOWN_FACES_DIR, log_path=LOG_PATH
    )

    for image_file, predictions in results.items():
        if not predictions:
            print(f"{image_file}: no faces detected")
            continue
        names = ", ".join(name for name, _location in predictions)
        print(f"{image_file}: {names}")

    print(f"\nLabeled copies saved as labeled_<filename> inside {TEST_DIR}")
    print(f"Recognition log: {LOG_PATH}")


if __name__ == "__main__":
    main()
