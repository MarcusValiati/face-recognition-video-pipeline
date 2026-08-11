"""
K-Nearest-Neighbors face recognition - core library.

Trains a KNN classifier on labeled face photos (one subdirectory per person
under a training directory) using 128-d face embeddings from
`face_recognition` (dlib's ResNet-based face encoder), then uses it to
recognize faces in new images.

Based on the classic face_recognition KNN example
(https://github.com/ageitgey/face_recognition).
"""

from __future__ import annotations

import math
import os
import pickle
import uuid
from pathlib import Path
from typing import Optional

import face_recognition
from face_recognition.face_recognition_cli import image_files_in_folder
from PIL import Image, ImageDraw, ImageFont
from sklearn import neighbors

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}


def has_allowed_extension(filepath: str) -> bool:
    """Case-insensitive check that `filepath` has one of ALLOWED_EXTENSIONS.

    The original scripts checked extensions with an exact-case comparison
    (`splitext(path)[1][1:] not in ALLOWED_EXTENSIONS`) and with
    `filename.endswith(tuple(allowed_extensions))`. Both reject perfectly
    valid files whose extension isn't lowercase (e.g. "Photo.JPG"), and the
    `endswith` form can also match filenames that merely end in the letters
    "png"/"jpg"/"jpeg" without an actual extension. This single, shared
    helper fixes both.
    """
    suffix = Path(filepath).suffix.lower().lstrip(".")
    return suffix in ALLOWED_EXTENSIONS


def train(
    train_dir: str,
    model_save_path: Optional[str] = None,
    n_neighbors: Optional[int] = None,
    knn_algo: str = "ball_tree",
    verbose: bool = False,
) -> neighbors.KNeighborsClassifier:
    """Train a KNN face-recognition classifier.

    Expects `train_dir` to contain one subdirectory per person, each holding
    one or more face images of that person (photos from different angles
    all help, as long as each photo shows exactly one face):

        train_dir/
        ├── alice/
        │   ├── img1.jpg
        │   └── img2.jpg
        └── bob/
            └── img1.jpg

    Parameters
    ----------
    train_dir : str
        Path to the training directory, structured as above.
    model_save_path : str, optional
        If given, the trained classifier is pickled to this path.
    n_neighbors : int, optional
        Number of neighbors for the KNN classifier. If None, a reasonable
        default is chosen automatically as `round(sqrt(n_training_images))`.
    knn_algo : str, default "ball_tree"
        Underlying nearest-neighbor search algorithm; passed through to
        `sklearn.neighbors.KNeighborsClassifier`.
    verbose : bool, default False
        Print progress and per-image warnings (e.g. images skipped because
        no face, or more than one face, was found).

    Returns
    -------
    sklearn.neighbors.KNeighborsClassifier
        The trained classifier.

    Raises
    ------
    ValueError
        If no usable training images (with exactly one detected face) were
        found under `train_dir`. Training on zero images previously raised
        an opaque error straight from scikit-learn; this raises a clear one
        instead, which matters here since `unknown_face_clustering.py` calls
        `train()` on a single photo at a time and needs to handle that photo
        having zero or multiple detected faces gracefully.
    """
    encodings = []
    labels = []

    for person_name in os.listdir(train_dir):
        person_dir = os.path.join(train_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        for image_path in image_files_in_folder(person_dir):
            image = face_recognition.load_image_file(image_path)
            face_bounding_boxes = face_recognition.face_locations(image)

            if len(face_bounding_boxes) != 1:
                if verbose:
                    reason = "didn't find a face" if len(face_bounding_boxes) < 1 else "found more than one face"
                    print(f"Image {image_path} not suitable for training: {reason}")
                continue

            encodings.append(face_recognition.face_encodings(image, known_face_locations=face_bounding_boxes)[0])
            labels.append(person_name)

    if not encodings:
        raise ValueError(
            f"No usable training images found under {train_dir!r}. Each person's "
            "folder needs at least one image with exactly one detected face."
        )

    if n_neighbors is None:
        n_neighbors = max(1, round(math.sqrt(len(encodings))))
        if verbose:
            print("Chose n_neighbors automatically:", n_neighbors)

    knn_clf = neighbors.KNeighborsClassifier(n_neighbors=n_neighbors, algorithm=knn_algo, weights="distance")
    knn_clf.fit(encodings, labels)

    if model_save_path is not None:
        with open(model_save_path, "wb") as f:
            pickle.dump(knn_clf, f)

    return knn_clf


def predict(
    img_path: str,
    knn_clf: Optional[neighbors.KNeighborsClassifier] = None,
    model_path: Optional[str] = None,
    distance_threshold: float = 0.4,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Recognize faces in an image file using a trained KNN classifier.

    Parameters
    ----------
    img_path : str
        Path to the image file to run recognition on.
    knn_clf : sklearn.neighbors.KNeighborsClassifier, optional
        A pre-loaded classifier. Provide this or `model_path`, not both.
    model_path : str, optional
        Path to a pickled classifier, loaded if `knn_clf` isn't given.
    distance_threshold : float, default 0.4
        Maximum face-embedding distance for a match to be accepted; faces
        with no close-enough match are labeled "unknown". Lower values are
        stricter.

    Returns
    -------
    list[tuple[str, tuple[int, int, int, int]]]
        `(name, (top, right, bottom, left))` for each detected face.

    Raises
    ------
    ValueError
        If `img_path` doesn't exist or isn't a supported image type, or if
        neither `knn_clf` nor `model_path` is provided.
    """
    if not os.path.isfile(img_path) or not has_allowed_extension(img_path):
        raise ValueError(f"Invalid image path: {img_path!r}")

    if knn_clf is None and model_path is None:
        raise ValueError("Must supply a classifier via knn_clf or model_path")

    if knn_clf is None:
        with open(model_path, "rb") as f:
            knn_clf = pickle.load(f)

    image = face_recognition.load_image_file(img_path)
    face_locations = face_recognition.face_locations(image)
    if not face_locations:
        return []

    face_encodings = face_recognition.face_encodings(image, known_face_locations=face_locations)
    closest_distances = knn_clf.kneighbors(face_encodings, n_neighbors=1)
    is_match = [closest_distances[0][i][0] <= distance_threshold for i in range(len(face_locations))]

    predicted_names = knn_clf.predict(face_encodings)
    return [
        (name, location) if matched else ("unknown", location)
        for name, location, matched in zip(predicted_names, face_locations, is_match)
    ]


def show_prediction_labels_on_image(
    img_path: str,
    predictions: list[tuple[str, tuple[int, int, int, int]]],
    unknown_faces_dir: Optional[str] = None,
) -> Image.Image:
    """Draw bounding boxes and name labels for each recognized face.

    Parameters
    ----------
    img_path : str
        Path to the original image (opened fresh here, at full quality,
        rather than reusing the array `predict()` already loaded).
    predictions : list[tuple[str, tuple[int, int, int, int]]]
        Output of `predict()`.
    unknown_faces_dir : str, optional
        If given, every face labeled "unknown" is cropped and saved into
        this directory (creating it if needed), for later review or
        clustering via `unknown_face_clustering.py`. Each crop gets a
        random unique filename (see note below) rather than being skipped.

    Returns
    -------
    PIL.Image.Image
        The labeled image, ready to `.save(...)`.

    Notes
    -----
    The original scripts named each saved "unknown" crop `unknown_{y}.png`,
    where `y` was a single module-level counter shared across all calls.
    That's fine for a single process, but `process_media.process_video`
    processes frames in a `ProcessPoolExecutor`: each worker process gets
    its *own* independent copy of that counter, starting from 0. Running
    several frames in parallel would then frequently produce multiple
    "unknown_0.png" files from different worker processes overwriting each
    other, silently losing detections. Using a random unique id per crop
    (`uuid.uuid4()`) avoids this regardless of how many processes are
    saving crops concurrently.
    """
    pil_image = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.load_default()

    for name, (top, right, bottom, left) in predictions:
        draw.rectangle(((left, top), (right, bottom)), outline=(0, 0, 255))

        if name == "unknown" and unknown_faces_dir is not None:
            os.makedirs(unknown_faces_dir, exist_ok=True)
            crop = pil_image.crop((left, top, right, bottom))
            crop.save(os.path.join(unknown_faces_dir, f"unknown_{uuid.uuid4().hex[:12]}.png"))

        text_bbox = draw.textbbox((0, 0), name, font=font)
        text_width, text_height = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
        draw.rectangle(((left, bottom - text_height - 10), (right, bottom)), fill=(0, 0, 255), outline=(0, 0, 255))
        draw.text((left + 6, bottom - text_height - 5), name, fill=(255, 255, 255), font=font)

    del draw
    return pil_image
