"""
Group unrecognized ("unknown") face crops by identity, so a person who
appears repeatedly but isn't in the training set gets consolidated into one
folder instead of many separately-named crops.

Works by repeatedly picking one not-yet-grouped crop, training a throwaway
one-person KNN classifier on it alone, and using that to find every other
crop that matches the same person closely enough.
"""

from __future__ import annotations

import os
import shutil
from typing import Optional

from face_recognition_knn import has_allowed_extension, predict, train


def process_unknown_faces(unknown_folder: str, distance_threshold: float = 0.4) -> int:
    """Cluster the unlabeled face crops in `unknown_folder` by identity.

    For each not-yet-grouped crop, trains a single-person KNN classifier on
    it, uses that classifier to find other crops that match closely enough
    (within `distance_threshold`), and moves all matches into a new
    `unknown_folder/unknown_<i>/` subfolder.

    Parameters
    ----------
    unknown_folder : str
        Directory containing loose "unknown" face crops (e.g. saved by
        `face_recognition_knn.show_prediction_labels_on_image` during
        batch processing).
    distance_threshold : float, default 0.4
        Passed through to `predict()` when matching crops against the
        one-person reference classifier.

    Returns
    -------
    int
        Number of distinct identities the crops were grouped into.

    Notes
    -----
    If a candidate reference crop has zero or more than one detected face
    (so `train()` on it alone would have no usable training image), it is
    skipped and left in place rather than crashing the whole batch — the
    original implementation had no such guard, so a single bad crop (a
    blurry frame, a false detection with no real face in it) would raise an
    uncaught exception from `train()` and stop the entire clustering run.
    """
    temp_train_folder = os.path.join(unknown_folder, "temp_train")
    identity_index = 0

    remaining = [f for f in os.listdir(unknown_folder) if has_allowed_extension(f)]

    while remaining:
        reference_file = remaining[0]
        reference_path = os.path.join(unknown_folder, reference_file)
        reference_label = f"unknown_{identity_index}"

        reference_class_dir = os.path.join(temp_train_folder, reference_label)
        os.makedirs(reference_class_dir, exist_ok=True)
        shutil.copy(reference_path, os.path.join(reference_class_dir, reference_file))

        try:
            reference_clf = train(temp_train_folder, n_neighbors=1)
        except ValueError:
            # The reference crop itself had no usable single-face detection;
            # leave it where it is and move on to the next candidate instead
            # of aborting the whole clustering run.
            shutil.rmtree(temp_train_folder)
            remaining = remaining[1:]
            continue

        same_identity_files = [reference_file]
        for candidate_file in remaining[1:]:
            candidate_path = os.path.join(unknown_folder, candidate_file)
            predictions = predict(candidate_path, knn_clf=reference_clf, distance_threshold=distance_threshold)
            if predictions and predictions[0][0] == reference_label:
                same_identity_files.append(candidate_file)

        identity_folder = os.path.join(unknown_folder, reference_label)
        os.makedirs(identity_folder, exist_ok=True)
        for filename in same_identity_files:
            shutil.move(os.path.join(unknown_folder, filename), os.path.join(identity_folder, filename))

        shutil.rmtree(temp_train_folder)
        remaining = [f for f in os.listdir(unknown_folder) if has_allowed_extension(f)]
        identity_index += 1

    return identity_index
