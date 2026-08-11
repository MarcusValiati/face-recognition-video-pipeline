# Face Recognition - Video & Unknown-Face Clustering

Batch face recognition over photos and video, built on a K-Nearest-Neighbors
classifier over 128-d face embeddings from `face_recognition` (dlib's
ResNet-based face encoder). Extracts frames from a video, recognizes every
face in each frame in parallel, logs every recognition event, and can group
unrecognized ("unknown") faces by identity for later labeling.

## Overview

Given a folder of labeled reference photos (one subfolder per person, ideally
with a few photos from different angles each), a KNN classifier is trained
on their face embeddings. New photos or video frames are then recognized by
comparing their face embeddings against the training set; a face with no
close-enough match is labeled "unknown" and its crop is saved for later
review.

The `unknown_face_clustering` module goes one step further: it groups the
saved "unknown" crops by identity (without knowing anyone's name), so a
person who appears repeatedly in your footage but isn't in the training set
gets consolidated into one folder -- useful for spotting frequent unlabeled
visitors and, if you want to, moving that folder into the training set with
a real name.

## Repository structure

```
face-recognition-video-clustering/
├── face_recognition_knn.py     # Core: train(), predict(), draw/label + save unknown crops
├── media_processing.py         # Batch recognition over image folders and video files
├── unknown_face_clustering.py  # Group "unknown" face crops by identity
├── run_batch_test.py           # Quick sanity check against a folder of test photos
├── run_folder_watcher.py       # Watches a folder for new videos and processes each one
├── requirements.txt
└── knn_examples/
    ├── train/                  # One subfolder per known person, with their face photos
    │   ├── alice/
    │   └── bob/
    ├── test/
    │   ├── first_test/         # A few photos to sanity-check recognition
    │   └── *.mp4 / *.avi       # Videos to be watched/processed
    └── train_unknown/          # Auto-saved crops of unrecognized faces
```

## Installation

`face_recognition` depends on `dlib`, a C++ library with Python bindings
that compiles from source when installed via `pip`. Install the system
packages `dlib` needs *before* installing the Python requirements --
including a full BLAS/LAPACK implementation, which is easy to end up
missing and causes an import-time error later (see below):

```bash
# Debian/Ubuntu
sudo apt-get install -y cmake build-essential libopenblas-dev liblapack-dev

# macOS
xcode-select --install
brew install cmake openblas
```

Then install the Python packages:

```bash
pip install -r requirements.txt
```

The `dlib` build can take several minutes.

**If you already have a broken `dlib` install** -- e.g. you see

```
ImportError: .../_dlib_pybind11...so: undefined symbol: cblas_dtrsm
```

when running any script here, `dlib` was compiled without a full BLAS
library available, so its compiled extension is missing linear-algebra
symbols it needs at import time. Fix it with a clean reinstall after
installing the BLAS/LAPACK development packages:

```bash
sudo apt-get install -y libopenblas-dev liblapack-dev
pip uninstall dlib face_recognition -y
pip install --no-cache-dir dlib
pip install face_recognition
```

If you're on conda/miniconda and this still doesn't resolve it, installing
`dlib` from conda-forge instead of pip is a reliable alternative -- that
build is linked against the BLAS already inside your conda environment,
avoiding the mismatch entirely:

```bash
pip uninstall dlib face_recognition -y
conda install -c conda-forge dlib
pip install face_recognition
```

Verify the fix with a plain import before running anything else:

```bash
python -c "import face_recognition; print('ok')"
```

## Data

```
knn_examples/train/
├── alice/
│   ├── photo1.jpg
│   └── photo2.jpg
└── bob/
    └── photo1.jpg

knn_examples/test/
├── first_test/
│   ├── photo1.jpg
│   └── photo2.jpg
└── party.mp4
```

Only `.png`, `.jpg`, and `.jpeg` files are used (case-insensitively); each
training photo should contain exactly one face.

## Usage

**Quick sanity check** against a folder of test photos:

```bash
python run_batch_test.py
```

Trains the classifier from `knn_examples/train`, runs it against every image
in `knn_examples/test/first_test`, and prints what it recognized. Labeled
copies (`labeled_<filename>`) are saved alongside the originals.

**Watch a folder for videos** and process each one as it appears:

```bash
python run_folder_watcher.py
```

Polls `knn_examples/test` every 15 seconds for new `.mp4`/`.avi`/`.mov`
files, extracts frames from each (keeping every 5th frame by default -- see
`FRAME_STRIDE` in the config block), and runs recognition on them in
parallel across CPU cores. Labeled frames are saved under
`knn_examples/test/rec_<n>/`. While it's running, type `u` and press Enter
at any time to cluster the accumulated unknown-face crops by identity.

To use the pieces directly, e.g. on a single video:

```python
from face_recognition_knn import train
from media_processing import process_video

classifier = train("knn_examples/train", model_save_path="trained_knn_model.clf")
process_video("party.mp4", "output", classifier, unknown_faces_dir="knn_examples/train_unknown")
```

## References

- [face_recognition](https://github.com/ageitgey/face_recognition) -- the
  Python library wrapping dlib's face detection and recognition models.
- King, D. E. (2009). *Dlib-ml: A Machine Learning Toolkit.* JMLR, 10,
  1755-1758.

## License

MIT (or your preferred license -- add a `LICENSE` file to the repository).
