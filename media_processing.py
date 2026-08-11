"""
Batch face recognition over images and video files.

Splits a video into frames, runs the trained KNN classifier
(`face_recognition_knn.predict`) on each frame (in parallel, across
processes), saves labeled copies, and logs each recognition event to a
simple text log.
"""

from __future__ import annotations

import multiprocessing
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Optional

import cv2

from face_recognition_knn import has_allowed_extension, predict, show_prediction_labels_on_image


def log_recognition_event(name: str, log_path: str = "usuarios.txt") -> None:
    """Append a single `name;YYYY;MM;DD;HH;MM;SS` line to the log file."""
    with open(log_path, "a") as f:
        f.write(f"\n{name};{time.strftime('%Y;%m;%d;%H;%M;%S')}")


def process_image(
    image_file: str,
    classifier,
    input_folder: str,
    unknown_faces_dir: Optional[str] = None,
    log_path: str = "usuarios.txt",
    labeled_output_folder: Optional[str] = None,
) -> list[tuple[str, tuple[int, int, int, int]]]:
    """Recognize faces in one image, save a labeled copy, and log the result.

    Parameters
    ----------
    image_file : str
        Filename (not full path) of the image inside `input_folder`.
    classifier : sklearn.neighbors.KNeighborsClassifier
        Trained classifier, as returned by `face_recognition_knn.train`.
    input_folder : str
        Directory containing `image_file`.
    unknown_faces_dir : str, optional
        If given, unrecognized ("unknown") faces are cropped and saved here
        for later review (see `show_prediction_labels_on_image`).
    log_path : str, default "usuarios.txt"
        Path to the recognition log file.
    labeled_output_folder : str, optional
        Directory the labeled copy is saved into; defaults to
        `input_folder`. `process_video` passes a folder *outside* the
        temporary frame-extraction directory here — see the note in
        `process_video` for why that matters.

    Returns
    -------
    list[tuple[str, tuple[int, int, int, int]]]
        The raw predictions for this image.
    """
    full_path = os.path.join(input_folder, image_file)
    predictions = predict(full_path, knn_clf=classifier)

    for name, _location in predictions:
        log_recognition_event(name, log_path=log_path)

    labeled_image = show_prediction_labels_on_image(full_path, predictions, unknown_faces_dir=unknown_faces_dir)
    output_folder = labeled_output_folder or input_folder
    os.makedirs(output_folder, exist_ok=True)
    labeled_image.save(os.path.join(output_folder, f"labeled_{image_file}"))

    return predictions


def split_video_into_frames(video_path: str, output_folder: str, frame_stride: int = 1) -> int:
    """Extract frames from a video into `output_folder` as `frame_%04d.png`.

    Parameters
    ----------
    video_path : str
        Path to the input video (.mp4, .avi, .mov, ...; anything OpenCV
        can decode).
    output_folder : str
        Directory the extracted frames are written to (created if needed).
    frame_stride : int, default 1
        Keep every Nth frame. For a short clip where a few people appear
        briefly, running face recognition on *every single frame* (the
        original default) is usually unnecessary and much slower than it
        needs to be -- consecutive frames rarely differ enough to change
        the recognition result. A stride of 5-10 (a handful of samples per
        second, for a typical 24-30 fps video) is a reasonable starting
        point; set `frame_stride=1` to reproduce the original behavior.

    Returns
    -------
    int
        Number of frames written.
    """
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    frame_index = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_index % frame_stride == 0:
            frame_filename = os.path.join(output_folder, f"frame_{frame_index:04d}.png")
            cv2.imwrite(frame_filename, frame)
            saved_count += 1
        frame_index += 1

    cap.release()
    return saved_count


def process_video(
    video_path: str,
    output_folder: str,
    classifier,
    unknown_faces_dir: Optional[str] = None,
    log_path: str = "usuarios.txt",
    frame_stride: int = 1,
    max_workers: Optional[int] = None,
) -> None:
    """Extract frames from a video and recognize faces in each, in parallel.

    Parameters
    ----------
    video_path : str
        Path to the input video.
    output_folder : str
        Directory the labeled frames are written to (a temporary
        `temp_frames` subdirectory is created and removed afterward).
    classifier : sklearn.neighbors.KNeighborsClassifier
        Trained classifier.
    unknown_faces_dir : str, optional
        Passed through to `process_image`.
    log_path : str, default "usuarios.txt"
        Passed through to `process_image`.
    frame_stride : int, default 1
        Passed through to `split_video_into_frames`.
    max_workers : int, optional
        Number of worker processes; defaults to the number of CPUs.

    Notes
    -----
    The original implementation extracted frames into a `temp_frames`
    subdirectory, saved each labeled frame *into that same subdirectory*
    (via `process_image`'s default of labeling next to the source image),
    and then deleted that entire subdirectory as "cleanup" once processing
    finished — destroying every labeled frame it had just produced. The
    only things that ever survived a `process_video` call were the log
    file and any cropped "unknown" faces (saved elsewhere). This passes
    `output_folder` itself as `labeled_output_folder`, so labeled frames
    are written outside the temporary directory and survive the cleanup.
    """
    temp_folder = os.path.join(output_folder, "temp_frames")
    split_video_into_frames(video_path, temp_folder, frame_stride=frame_stride)

    image_files = [f for f in os.listdir(temp_folder) if has_allowed_extension(f)]

    with ProcessPoolExecutor(max_workers=max_workers or multiprocessing.cpu_count()) as executor:
        futures = [
            executor.submit(
                process_image, image_file, classifier, temp_folder, unknown_faces_dir, log_path, output_folder
            )
            for image_file in image_files
        ]
        for future in as_completed(futures):
            future.result()  # re-raise any worker exception in the main process

    shutil.rmtree(temp_folder)


def process_image_folder(
    input_folder: str,
    classifier,
    unknown_faces_dir: Optional[str] = None,
    log_path: str = "usuarios.txt",
) -> dict[str, list[tuple[str, tuple[int, int, int, int]]]]:
    """Run recognition on every image in a folder (e.g. a one-off test batch).

    Parameters
    ----------
    input_folder : str
        Directory of images to test, e.g. `knn_examples/test/first_test`.
    classifier : sklearn.neighbors.KNeighborsClassifier
        Trained classifier.
    unknown_faces_dir, log_path
        Passed through to `process_image`.

    Returns
    -------
    dict[str, list[tuple[str, tuple[int, int, int, int]]]]
        Predictions per image filename.
    """
    image_files = [f for f in os.listdir(input_folder) if has_allowed_extension(f)]
    return {f: process_image(f, classifier, input_folder, unknown_faces_dir, log_path) for f in image_files}
