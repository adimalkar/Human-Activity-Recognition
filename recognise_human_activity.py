"""Human activity recognition using an OpenCV DNN ResNet-34 Kinetics model."""

from __future__ import annotations

import argparse
import sys
from collections import Counter, deque
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - handled cleanly when OpenCV is absent
    cv2 = None

DEFAULT_CLASSES_PATH = "model/action_recognition_kinetics.txt"
DEFAULT_MODEL_PATH = "model/resnet-34_kinetics.onnx"
DEFAULT_VIDEO_PATH = "test/example1.mp4"
DEFAULT_SAMPLE_DURATION = 16
DEFAULT_SAMPLE_SIZE = 112
DEFAULT_CONFIDENCE_THRESHOLD = 0.30
DEFAULT_SMOOTHING_WINDOW = 6
UNCERTAIN_LABEL = "Uncertain"
KINETICS_MEAN = (114.7748, 107.7354, 99.4750)
FRAME_DISPLAY_SIZE = (550, 400)


def _require_cv2() -> Any:
    """Return the imported cv2 module or raise a clear runtime error."""
    if cv2 is None:
        raise RuntimeError(
            "OpenCV (cv2) is required for video capture and DNN inference."
        )
    return cv2


def load_classes(classes_path: str | Path) -> list[str]:
    """Load non-empty class labels from a newline-delimited text file."""
    path = Path(classes_path)
    if not path.is_file():
        raise FileNotFoundError(f"Class labels file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        classes = [line.strip() for line in handle if line.strip()]

    if not classes:
        raise ValueError(f"Class labels file is empty: {path}")

    return classes


class Parameters:
    """Configuration container for activity recognition paths and hyperparameters."""

    def __init__(
        self,
        classes_path: str | Path = DEFAULT_CLASSES_PATH,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        video_path: str | int | None = DEFAULT_VIDEO_PATH,
        sample_duration: int = DEFAULT_SAMPLE_DURATION,
        sample_size: int = DEFAULT_SAMPLE_SIZE,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        smoothing_window: int = DEFAULT_SMOOTHING_WINDOW,
    ) -> None:
        if sample_duration < 1:
            raise ValueError("sample_duration must be at least 1")
        if sample_size < 1:
            raise ValueError("sample_size must be at least 1")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        if smoothing_window < 1:
            raise ValueError("smoothing_window must be at least 1")

        self.CLASSES: list[str] = load_classes(classes_path)
        self.ACTION_RESNET: str = str(model_path)
        self.VIDEO_PATH: str | int | None = video_path
        self.SAMPLE_DURATION: int = sample_duration
        self.SAMPLE_SIZE: int = sample_size
        self.CONFIDENCE_THRESHOLD: float = confidence_threshold
        self.SMOOTHING_WINDOW: int = smoothing_window


def compute_softmax_probabilities(logits: np.ndarray | Sequence[float]) -> np.ndarray:
    """Compute numerically stable softmax probabilities from 1D or (1, N) logits."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(
            f"logits must be a non-empty 1D or (1, N) array, got shape {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contain non-finite values (NaN or Inf)")

    shifted = arr - np.max(arr)
    exp_logits = np.exp(shifted)
    total = float(np.sum(exp_logits))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("softmax normalization failed due to invalid exponential sum")

    return exp_logits / total


def select_top_prediction(
    probabilities: np.ndarray | Sequence[float],
    classes: Sequence[str],
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    uncertain_label: str = UNCERTAIN_LABEL,
) -> tuple[str, float]:
    """Select the top class label if confidence meets threshold, else uncertain."""
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be between 0.0 and 1.0")
    if not classes:
        raise ValueError("classes must not be empty")

    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim != 1 or probs.size == 0:
        raise ValueError(
            f"probabilities must be a non-empty 1D array, got shape {probs.shape}"
        )
    if probs.size != len(classes):
        raise ValueError(
            f"probabilities length ({probs.size}) does not match classes ({len(classes)})"
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError("probabilities contain non-finite values")

    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    label = classes[top_idx] if confidence >= confidence_threshold else uncertain_label
    return label, confidence


def smooth_activity_predictions(
    recent_predictions: Sequence[str] | deque[str],
    uncertain_label: str = UNCERTAIN_LABEL,
) -> str:
    """Return majority-vote label across recent predictions, breaking ties by recency."""
    history = list(recent_predictions)
    if not history:
        return uncertain_label

    counts = Counter(history)
    last_seen: dict[str, int] = {}
    for idx, label in enumerate(history):
        last_seen[label] = idx

    return max(counts, key=lambda label: (counts[label], last_seen[label]))


def format_activity_banner(
    smoothed_label: str,
    confidence: float,
    uncertain_label: str = UNCERTAIN_LABEL,
) -> str:
    """Format the overlay text for the predicted activity banner."""
    if smoothed_label == uncertain_label:
        return "Uncertain / Idle"
    return f"{smoothed_label} ({confidence * 100:.1f}%)"


def build_clip_blob(
    frames: Sequence[np.ndarray],
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> np.ndarray:
    """Convert a sequence of frames into a (1, C, D, H, W) ResNet-3D input blob."""
    if sample_size < 1:
        raise ValueError("sample_size must be at least 1")

    frame_list = list(frames)
    if not frame_list:
        raise ValueError("frames buffer must not be empty")

    for idx, frame in enumerate(frame_list):
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError(f"frame at index {idx} is empty or None")

    cv2_mod = _require_cv2()
    image_blob = cv2_mod.dnn.blobFromImages(
        frame_list,
        1.0,
        (sample_size, sample_size),
        KINETICS_MEAN,
        swapRB=True,
        crop=True,
    )
    image_blob = np.transpose(image_blob, (1, 0, 2, 3))
    return np.expand_dims(image_blob, axis=0)


def predict_clip_activity(
    net: Any,
    frames: Sequence[np.ndarray],
    classes: Sequence[str],
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[str, float]:
    """Run forward inference on a buffered clip and return (label, confidence)."""
    image_blob = build_clip_blob(frames, sample_size=sample_size)
    net.setInput(image_blob)
    outputs = net.forward()
    probabilities = compute_softmax_probabilities(outputs)
    return select_top_prediction(
        probabilities,
        classes,
        confidence_threshold=confidence_threshold,
    )


def draw_activity_banner(frame: np.ndarray, display_text: str) -> np.ndarray:
    """Draw the dynamic activity status banner onto a frame in place."""
    cv2_mod = _require_cv2()
    banner_width = max(340, len(display_text) * 14 + 20)
    cv2_mod.rectangle(frame, (0, 0), (banner_width, 45), (20, 20, 20), -1)
    cv2_mod.rectangle(frame, (0, 0), (banner_width, 45), (0, 255, 120), 2)
    cv2_mod.putText(
        frame,
        display_text,
        (12, 30),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
    )
    return frame


def run_recognition(
    param: Parameters,
    display: bool = True,
    max_frames: int | None = None,
) -> int:
    """Execute video capture and human activity recognition, returning frames read."""
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1 when provided")

    cv2_mod = _require_cv2()

    model_path = Path(param.ACTION_RESNET)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    source: str | int
    if param.VIDEO_PATH is None or param.VIDEO_PATH == "":
        source = 0
    elif isinstance(param.VIDEO_PATH, int):
        source = param.VIDEO_PATH
    else:
        video_file = Path(param.VIDEO_PATH)
        if not video_file.is_file():
            raise FileNotFoundError(f"Video file not found: {video_file}")
        source = str(video_file)

    print("[INFO] loading human activity recognition model...")
    net = cv2_mod.dnn.readNet(model=str(model_path))

    print("[INFO] accessing video stream...")
    vs = cv2_mod.VideoCapture(source)
    captures: deque[np.ndarray] = deque(maxlen=param.SAMPLE_DURATION)
    recent_predictions: deque[str] = deque(maxlen=param.SMOOTHING_WINDOW)
    frames_read = 0

    try:
        if not vs.isOpened():
            raise RuntimeError(f"Unable to open video stream: {source!r}")

        while max_frames is None or frames_read < max_frames:
            grabbed, capture = vs.read()
            if not grabbed or capture is None or getattr(capture, "size", 0) == 0:
                print("[INFO] no capture read from stream - exiting")
                break

            frames_read += 1
            capture = cv2_mod.resize(capture, dsize=FRAME_DISPLAY_SIZE)
            captures.append(capture)

            if len(captures) < param.SAMPLE_DURATION:
                continue

            raw_label, confidence = predict_clip_activity(
                net,
                captures,
                param.CLASSES,
                sample_size=param.SAMPLE_SIZE,
                confidence_threshold=param.CONFIDENCE_THRESHOLD,
            )
            recent_predictions.append(raw_label)

            smoothed_label = smooth_activity_predictions(recent_predictions)
            display_text = format_activity_banner(smoothed_label, confidence)
            draw_activity_banner(capture, display_text)

            if display:
                cv2_mod.imshow("Human Activity Recognition", capture)
                key = cv2_mod.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
    finally:
        vs.release()
        if display:
            cv2_mod.destroyAllWindows()

    return frames_read


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for human activity recognition."""
    parser = argparse.ArgumentParser(
        description="Recognise human activities in a video file or webcam stream."
    )
    parser.add_argument(
        "--video",
        default=DEFAULT_VIDEO_PATH,
        help="Path to input video file, or empty string for default webcam.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=None,
        help="Camera device index (overrides --video).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_PATH,
        help="Path to the ONNX action recognition model.",
    )
    parser.add_argument(
        "--classes",
        default=DEFAULT_CLASSES_PATH,
        help="Path to the newline-delimited class labels file.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Minimum softmax probability to accept a predicted class.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV GUI window rendering.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for human activity recognition."""
    args = parse_args(argv)
    video_source: str | int | None = (
        args.camera if args.camera is not None else args.video
    )
    try:
        param = Parameters(
            classes_path=args.classes,
            model_path=args.model,
            video_path=video_source,
            confidence_threshold=args.confidence_threshold,
        )
        run_recognition(param, display=not args.no_display)
        return 0
    except KeyboardInterrupt:
        print("\n[INFO] interrupted by user")
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
