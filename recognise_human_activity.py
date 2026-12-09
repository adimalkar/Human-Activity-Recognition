"""Human activity recognition using an OpenCV DNN ResNet-34 Kinetics model."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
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
DEFAULT_CLIP_STRIDE = 1
DEFAULT_OUTPUT_FPS = 30.0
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


def _validate_int_range(value: int, name: str, *, minimum: int) -> int:
    """Validate an integer parameter (rejecting booleans) against a lower bound."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _validate_probability(value: float, name: str) -> float:
    """Validate a finite probability/threshold value within [0.0, 1.0]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number between 0.0 and 1.0")
    numeric = float(value)
    if not math.isfinite(numeric) or not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{name} must be between 0.0 and 1.0")
    return numeric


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
        clip_stride: int = DEFAULT_CLIP_STRIDE,
    ) -> None:
        validated_duration = _validate_int_range(
            sample_duration, "sample_duration", minimum=1
        )
        validated_size = _validate_int_range(sample_size, "sample_size", minimum=1)
        validated_threshold = _validate_probability(
            confidence_threshold, "confidence_threshold"
        )
        validated_smoothing = _validate_int_range(
            smoothing_window, "smoothing_window", minimum=1
        )
        validated_stride = _validate_int_range(clip_stride, "clip_stride", minimum=1)

        if isinstance(video_path, bool):
            raise ValueError("video_path must not be a boolean")
        if isinstance(video_path, int) and video_path < 0:
            raise ValueError("camera index must be non-negative")

        self.CLASSES: list[str] = load_classes(classes_path)
        self.ACTION_RESNET: str = str(model_path)
        self.VIDEO_PATH: str | int | None = video_path
        self.SAMPLE_DURATION: int = validated_duration
        self.SAMPLE_SIZE: int = validated_size
        self.CONFIDENCE_THRESHOLD: float = validated_threshold
        self.SMOOTHING_WINDOW: int = validated_smoothing
        self.CLIP_STRIDE: int = validated_stride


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
    threshold = _validate_probability(confidence_threshold, "confidence_threshold")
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
    if np.any(probs < 0.0):
        raise ValueError("probabilities must be non-negative")

    top_idx = int(np.argmax(probs))
    confidence = float(probs[top_idx])
    label = classes[top_idx] if confidence >= threshold else uncertain_label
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


def smooth_predictions_with_confidence(
    recent_predictions: Sequence[tuple[str, float]] | deque[tuple[str, float]],
    uncertain_label: str = UNCERTAIN_LABEL,
) -> tuple[str, float]:
    """Return majority-vote label and mean confidence for entries matching that label."""
    history = list(recent_predictions)
    if not history:
        return uncertain_label, 0.0

    smoothed_label = smooth_activity_predictions(
        [label for label, _ in history],
        uncertain_label=uncertain_label,
    )
    matching_confidences = [
        _validate_probability(conf, "confidence")
        for label, conf in history
        if label == smoothed_label
    ]
    mean_confidence = float(sum(matching_confidences) / len(matching_confidences))
    return smoothed_label, mean_confidence


def format_activity_banner(
    smoothed_label: str,
    confidence: float,
    uncertain_label: str = UNCERTAIN_LABEL,
) -> str:
    """Format the overlay text for the predicted activity banner."""
    validated_confidence = _validate_probability(confidence, "confidence")
    if smoothed_label == uncertain_label:
        return "Uncertain / Idle"
    return f"{smoothed_label} ({validated_confidence * 100:.1f}%)"


def pad_clip_frames(
    frames: Sequence[np.ndarray],
    target_length: int = DEFAULT_SAMPLE_DURATION,
) -> list[np.ndarray]:
    """Pad a non-empty frame buffer to target_length by repeating its final frame."""
    validated_target = _validate_int_range(target_length, "target_length", minimum=1)
    frame_list = list(frames)
    if not frame_list:
        raise ValueError("frames buffer must not be empty")
    if len(frame_list) >= validated_target:
        return frame_list
    pad_count = validated_target - len(frame_list)
    return frame_list + [frame_list[-1]] * pad_count


def build_clip_blob(
    frames: Sequence[np.ndarray],
    sample_size: int = DEFAULT_SAMPLE_SIZE,
) -> np.ndarray:
    """Convert a sequence of frames into a (1, C, D, H, W) ResNet-3D input blob."""
    validated_size = _validate_int_range(sample_size, "sample_size", minimum=1)

    frame_list = list(frames)
    if not frame_list:
        raise ValueError("frames buffer must not be empty")

    for idx, frame in enumerate(frame_list):
        if frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError(f"frame at index {idx} is empty or None")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(
                f"frame at index {idx} must be a 3-channel BGR image, got shape {frame.shape}"
            )

    cv2_mod = _require_cv2()
    image_blob = cv2_mod.dnn.blobFromImages(
        frame_list,
        1.0,
        (validated_size, validated_size),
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
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ValueError("frame must not be empty or None")

    cv2_mod = _require_cv2()
    desired_width = max(340, len(display_text) * 14 + 20)
    frame_width = frame.shape[1] if frame.ndim >= 2 else desired_width
    banner_width = min(desired_width, max(1, frame_width - 1))

    font_scale = 0.75
    estimated_text_width = max(1, len(display_text) * 14)
    available_text_width = max(1, banner_width - 24)
    if estimated_text_width > available_text_width:
        font_scale = max(0.4, 0.75 * (available_text_width / estimated_text_width))

    cv2_mod.rectangle(frame, (0, 0), (banner_width, 45), (20, 20, 20), -1)
    cv2_mod.rectangle(frame, (0, 0), (banner_width, 45), (0, 255, 120), 2)
    cv2_mod.putText(
        frame,
        display_text,
        (12, 30),
        cv2_mod.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        2,
    )
    return frame


@dataclass(frozen=True)
class RecognitionSummary:
    """Aggregated metrics from a completed activity recognition run."""

    frames_read: int
    clips_evaluated: int
    label_counts: dict[str, int]
    uncertain_clips: int
    dominant_label: str
    stopped_by_user: bool
    output_path: str | None = None


def summarize_predictions(
    predictions: Sequence[tuple[str, float]],
    frames_read: int,
    *,
    stopped_by_user: bool = False,
    output_path: str | None = None,
    uncertain_label: str = UNCERTAIN_LABEL,
) -> RecognitionSummary:
    """Build summary metrics for evaluated clips, selecting dominant non-uncertain label."""
    counts = Counter(label for label, _ in predictions)
    uncertain_clips = counts.get(uncertain_label, 0)
    confident_labels = [
        label for label, _ in predictions if label != uncertain_label
    ]
    dominant_label = (
        smooth_activity_predictions(confident_labels, uncertain_label=uncertain_label)
        if confident_labels
        else uncertain_label
    )
    return RecognitionSummary(
        frames_read=frames_read,
        clips_evaluated=len(predictions),
        label_counts=dict(counts),
        uncertain_clips=uncertain_clips,
        dominant_label=dominant_label,
        stopped_by_user=stopped_by_user,
        output_path=output_path,
    )


def _resolve_video_source(video_path: str | int | None) -> str | int:
    """Validate and resolve a file path or camera device index for VideoCapture."""
    if video_path is None or video_path == "":
        return 0
    if isinstance(video_path, bool):
        raise ValueError("video_path must not be a boolean")
    if isinstance(video_path, int):
        if video_path < 0:
            raise ValueError("camera index must be non-negative")
        return video_path
    video_file = Path(video_path)
    if not video_file.is_file():
        raise FileNotFoundError(f"Video file not found: {video_file}")
    return str(video_file)


def _resolve_output_fps(cv2_mod: Any, vs: Any) -> float:
    """Read stream FPS when valid, otherwise fall back to DEFAULT_OUTPUT_FPS."""
    cap_prop_fps = getattr(cv2_mod, "CAP_PROP_FPS", 5)
    getter = getattr(vs, "get", None)
    if not callable(getter):
        return DEFAULT_OUTPUT_FPS
    try:
        fps = float(getter(cap_prop_fps))
    except (TypeError, ValueError):
        return DEFAULT_OUTPUT_FPS
    if not math.isfinite(fps) or fps <= 0.0:
        return DEFAULT_OUTPUT_FPS
    return fps


def _create_video_writer(cv2_mod: Any, output_path: Path, vs: Any) -> Any:
    """Initialize and verify an OpenCV VideoWriter for annotated frames."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fps = _resolve_output_fps(cv2_mod, vs)
    fourcc = cv2_mod.VideoWriter_fourcc(*"mp4v")
    writer = cv2_mod.VideoWriter(str(output_path), fourcc, fps, FRAME_DISPLAY_SIZE)
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Unable to open output video writer: {output_path}")
    return writer


def _render_annotated_frame(
    cv2_mod: Any,
    frame: np.ndarray,
    display_text: str,
    *,
    display: bool,
    writer: Any | None,
) -> bool:
    """Draw banner on a frame copy, write/show it, and return True if 'q' is pressed."""
    display_frame = frame.copy()
    draw_activity_banner(display_frame, display_text)
    if writer is not None:
        writer.write(display_frame)
    if display:
        cv2_mod.imshow("Human Activity Recognition", display_frame)
        key = cv2_mod.waitKey(1) & 0xFF
        if key == ord("q"):
            return True
    return False


def recognize_activity(
    param: Parameters,
    display: bool = True,
    max_frames: int | None = None,
    output_path: str | Path | None = None,
) -> RecognitionSummary:
    """Execute video capture and human activity recognition, returning run summary."""
    if max_frames is not None:
        _validate_int_range(max_frames, "max_frames", minimum=1)

    resolved_output: Path | None = None
    if output_path is not None:
        if not str(output_path).strip():
            raise ValueError("output_path must not be empty")
        resolved_output = Path(output_path)
        if resolved_output.exists() and resolved_output.is_dir():
            raise ValueError(
                f"output_path must be a file path, not a directory: {resolved_output}"
            )

    cv2_mod = _require_cv2()

    model_path = Path(param.ACTION_RESNET)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    source = _resolve_video_source(param.VIDEO_PATH)

    print("[INFO] loading human activity recognition model...")
    net = cv2_mod.dnn.readNet(model=str(model_path))

    print("[INFO] accessing video stream...")
    vs = cv2_mod.VideoCapture(source)
    writer: Any | None = None
    captures: deque[np.ndarray] = deque(maxlen=param.SAMPLE_DURATION)
    recent_predictions: deque[tuple[str, float]] = deque(maxlen=param.SMOOTHING_WINDOW)
    clip_predictions: list[tuple[str, float]] = []
    frames_read = 0
    stopped_by_user = False
    latest_display_text: str | None = None

    try:
        if not vs.isOpened():
            raise RuntimeError(f"Unable to open video stream: {source!r}")

        if resolved_output is not None:
            writer = _create_video_writer(cv2_mod, resolved_output, vs)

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

            if (frames_read - param.SAMPLE_DURATION) % param.CLIP_STRIDE == 0:
                raw_label, confidence = predict_clip_activity(
                    net,
                    captures,
                    param.CLASSES,
                    sample_size=param.SAMPLE_SIZE,
                    confidence_threshold=param.CONFIDENCE_THRESHOLD,
                )
                recent_predictions.append((raw_label, confidence))
                clip_predictions.append((raw_label, confidence))

                smoothed_label, smoothed_confidence = smooth_predictions_with_confidence(
                    recent_predictions
                )
                latest_display_text = format_activity_banner(
                    smoothed_label, smoothed_confidence
                )

            if latest_display_text is not None:
                stopped_by_user = _render_annotated_frame(
                    cv2_mod,
                    capture,
                    latest_display_text,
                    display=display,
                    writer=writer,
                )
                if stopped_by_user:
                    break

        if (
            not stopped_by_user
            and not clip_predictions
            and 0 < len(captures) < param.SAMPLE_DURATION
        ):
            padded_clip = pad_clip_frames(captures, param.SAMPLE_DURATION)
            raw_label, confidence = predict_clip_activity(
                net,
                padded_clip,
                param.CLASSES,
                sample_size=param.SAMPLE_SIZE,
                confidence_threshold=param.CONFIDENCE_THRESHOLD,
            )
            recent_predictions.append((raw_label, confidence))
            clip_predictions.append((raw_label, confidence))
            smoothed_label, smoothed_confidence = smooth_predictions_with_confidence(
                recent_predictions
            )
            latest_display_text = format_activity_banner(
                smoothed_label, smoothed_confidence
            )
            _render_annotated_frame(
                cv2_mod,
                captures[-1],
                latest_display_text,
                display=display,
                writer=writer,
            )
    finally:
        try:
            if writer is not None:
                writer.release()
        finally:
            try:
                vs.release()
            finally:
                if display:
                    cv2_mod.destroyAllWindows()

    return summarize_predictions(
        clip_predictions,
        frames_read,
        stopped_by_user=stopped_by_user,
        output_path=str(resolved_output) if resolved_output is not None else None,
    )


def run_recognition(
    param: Parameters,
    display: bool = True,
    max_frames: int | None = None,
    output_path: str | Path | None = None,
) -> int:
    """Execute video capture and human activity recognition, returning frames read."""
    summary = recognize_activity(
        param,
        display=display,
        max_frames=max_frames,
        output_path=output_path,
    )
    print(
        f"[INFO] processed {summary.frames_read} frame(s), "
        f"{summary.clips_evaluated} clip(s), dominant={summary.dominant_label}"
    )
    return summary.frames_read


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
        "--sample-duration",
        type=int,
        default=DEFAULT_SAMPLE_DURATION,
        help="Number of consecutive frames per temporal clip.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Spatial crop size (pixels) expected by the model.",
    )
    parser.add_argument(
        "--smoothing-window",
        type=int,
        default=DEFAULT_SMOOTHING_WINDOW,
        help="Number of recent clip predictions used for temporal smoothing.",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_CLIP_STRIDE,
        help="Frame stride between consecutive clip inferences.",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Minimum softmax probability to accept a predicted class.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to read from the stream.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output video file path to save annotated frames.",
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
            sample_duration=args.sample_duration,
            sample_size=args.sample_size,
            confidence_threshold=args.confidence_threshold,
            smoothing_window=args.smoothing_window,
            clip_stride=args.stride,
        )
        run_kwargs: dict[str, Any] = {"display": not args.no_display}
        if args.max_frames is not None:
            run_kwargs["max_frames"] = args.max_frames
        if args.output is not None:
            run_kwargs["output_path"] = args.output
        run_recognition(param, **run_kwargs)
        return 0
    except KeyboardInterrupt:
        print("\n[INFO] interrupted by user")
        return 130
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
