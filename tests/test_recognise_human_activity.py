"""Offline unit tests for recognise_human_activity."""

from __future__ import annotations

import warnings
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import recognise_human_activity as rha


def _make_fake_cv2(
    frames: list[tuple[bool, np.ndarray | None]],
    *,
    opened: bool = True,
    logits: np.ndarray | None = None,
    logits_sequence: list[np.ndarray] | None = None,
    wait_key: int = 0,
    forward_exc: Exception | None = None,
    fps: float = 25.0,
    writer_opened: bool = True,
    write_exc: Exception | None = None,
) -> tuple[SimpleNamespace, dict[str, object]]:
    """Build a lightweight fake cv2 module and capture interaction state."""
    state: dict[str, object] = {
        "video_sources": [],
        "released": False,
        "destroyed": False,
        "imshow_calls": 0,
        "rectangles": [],
        "texts": [],
        "blob_calls": [],
        "blob_frame_max_pixels": [],
        "net_inputs": [],
        "resize_calls": 0,
        "writer_inits": [],
        "written_frames": 0,
        "writer_released": False,
    }
    frame_iter = iter(frames)
    logits_iter = iter(logits_sequence) if logits_sequence is not None else None

    class FakeVideoCapture:
        def __init__(self, source: object) -> None:
            state["video_sources"].append(source)

        def isOpened(self) -> bool:
            return opened

        def get(self, _prop_id: int) -> float:
            return fps

        def read(self) -> tuple[bool, np.ndarray | None]:
            try:
                return next(frame_iter)
            except StopIteration:
                return False, None

        def release(self) -> None:
            state["released"] = True

    class FakeVideoWriter:
        def __init__(
            self, path: str, fourcc: int, out_fps: float, frame_size: tuple[int, int]
        ) -> None:
            state["writer_inits"].append(
                {
                    "path": path,
                    "fourcc": fourcc,
                    "fps": out_fps,
                    "frame_size": frame_size,
                }
            )

        def isOpened(self) -> bool:
            return writer_opened

        def write(self, _frame: np.ndarray) -> None:
            if write_exc is not None:
                raise write_exc
            state["written_frames"] = int(state["written_frames"]) + 1

        def release(self) -> None:
            state["writer_released"] = True

    class FakeNet:
        def setInput(self, blob: np.ndarray) -> None:
            state["net_inputs"].append(blob.shape)

        def forward(self) -> np.ndarray:
            if forward_exc is not None:
                raise forward_exc
            if logits_iter is not None:
                try:
                    return next(logits_iter)
                except StopIteration:
                    pass
            if logits is None:
                return np.array([[5.0, 0.0, 0.0]], dtype=np.float32)
            return logits

    def blob_from_images(
        images: list[np.ndarray],
        scalefactor: float,
        size: tuple[int, int],
        mean: tuple[float, float, float],
        swapRB: bool = False,
        crop: bool = False,
    ) -> np.ndarray:
        state["blob_calls"].append(
            {
                "count": len(images),
                "scalefactor": scalefactor,
                "size": size,
                "mean": mean,
                "swapRB": swapRB,
                "crop": crop,
            }
        )
        state["blob_frame_max_pixels"].append([int(np.max(img)) for img in images])
        return np.zeros((len(images), 3, size[1], size[0]), dtype=np.float32)

    def resize(frame: np.ndarray, dsize: tuple[int, int]) -> np.ndarray:
        state["resize_calls"] = int(state["resize_calls"]) + 1
        return np.zeros((dsize[1], dsize[0], 3), dtype=frame.dtype)

    def rectangle(frame: np.ndarray, *args: object) -> None:
        state["rectangles"].append((frame, *args))
        if frame.ndim >= 2 and frame.shape[0] >= 10 and frame.shape[1] >= 10:
            frame[0:10, 0:10] = 255

    def put_text(*args: object) -> None:
        state["texts"].append(args)

    def imshow(_title: str, _frame: np.ndarray) -> None:
        state["imshow_calls"] = int(state["imshow_calls"]) + 1

    def wait_key_fn(_delay: int) -> int:
        return wait_key

    def destroy_all_windows() -> None:
        state["destroyed"] = True

    fake_cv2 = SimpleNamespace(
        CAP_PROP_FPS=5,
        FONT_HERSHEY_SIMPLEX=0,
        dnn=SimpleNamespace(
            readNet=lambda model: FakeNet(),
            blobFromImages=blob_from_images,
        ),
        VideoCapture=FakeVideoCapture,
        VideoWriter=FakeVideoWriter,
        VideoWriter_fourcc=lambda *_chars: 1234,
        resize=resize,
        rectangle=rectangle,
        putText=put_text,
        imshow=imshow,
        waitKey=wait_key_fn,
        destroyAllWindows=destroy_all_windows,
    )
    return fake_cv2, state


def test_load_classes_reads_kinetics_file_and_closes_handle(tmp_path: Path) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("  walking \n\nrunning\n  \njumping\n", encoding="utf-8")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ResourceWarning)
        labels = rha.load_classes(classes_file)

    assert labels == ["walking", "running", "jumping"]
    assert not any(issubclass(w.category, ResourceWarning) for w in caught)


def test_load_classes_from_repo_model_file() -> None:
    repo_classes = Path(__file__).resolve().parent.parent / rha.DEFAULT_CLASSES_PATH
    labels = rha.load_classes(repo_classes)
    assert len(labels) == 400
    assert labels[0] == "abseiling"


def test_load_classes_errors_on_missing_or_empty_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        rha.load_classes(tmp_path / "missing.txt")

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("\n  \n\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        rha.load_classes(empty_file)


def test_parameters_validation(tmp_path: Path) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")

    param = rha.Parameters(classes_path=classes_file, video_path=0)
    assert param.CLASSES == ["walking", "running"]
    assert param.SAMPLE_DURATION == 16
    assert param.SAMPLE_SIZE == 112
    assert param.VIDEO_PATH == 0

    with pytest.raises(ValueError, match="sample_duration"):
        rha.Parameters(classes_path=classes_file, sample_duration=0)
    with pytest.raises(ValueError, match="sample_size"):
        rha.Parameters(classes_path=classes_file, sample_size=0)
    with pytest.raises(ValueError, match="confidence_threshold"):
        rha.Parameters(classes_path=classes_file, confidence_threshold=1.5)
    with pytest.raises(ValueError, match="smoothing_window"):
        rha.Parameters(classes_path=classes_file, smoothing_window=0)


def test_compute_softmax_probabilities_numerical_stability() -> None:
    probs_1d = rha.compute_softmax_probabilities([1000.0, 1001.0, 999.0])
    probs_2d = rha.compute_softmax_probabilities([[1000.0, 1001.0, 999.0]])

    assert probs_1d.shape == (3,)
    assert np.allclose(probs_1d, probs_2d)
    assert np.isclose(np.sum(probs_1d), 1.0)
    assert np.all(np.isfinite(probs_1d))
    assert int(np.argmax(probs_1d)) == 1

    neg_probs = rha.compute_softmax_probabilities([-1000.0, -999.0, -1001.0])
    assert np.isclose(np.sum(neg_probs), 1.0)
    assert int(np.argmax(neg_probs)) == 1


@pytest.mark.parametrize(
    "bad_logits",
    [
        [],
        [[]],
        [[1.0, 2.0], [3.0, 4.0]],
        [1.0, np.nan],
        [1.0, np.inf],
        [-np.inf, -np.inf],
    ],
)
def test_compute_softmax_probabilities_rejects_invalid_logits(
    bad_logits: list[object],
) -> None:
    with pytest.raises(ValueError):
        rha.compute_softmax_probabilities(bad_logits)


def test_select_top_prediction_threshold_and_bounds() -> None:
    classes = ["walking", "running", "sitting"]

    label, conf = rha.select_top_prediction([0.1, 0.7, 0.2], classes, 0.30)
    assert label == "running"
    assert conf == pytest.approx(0.7)

    # Exact threshold boundary should be accepted.
    label_eq, conf_eq = rha.select_top_prediction([0.30, 0.40, 0.30], classes, 0.40)
    assert label_eq == "running"
    assert conf_eq == pytest.approx(0.40)

    # Below threshold falls back to Uncertain.
    label_low, conf_low = rha.select_top_prediction([0.35, 0.35, 0.30], classes, 0.50)
    assert label_low == rha.UNCERTAIN_LABEL
    assert conf_low == pytest.approx(0.35)

    # Mismatched lengths prevent out-of-bounds class indexing.
    with pytest.raises(ValueError, match="does not match"):
        rha.select_top_prediction([0.1, 0.9], classes)
    with pytest.raises(ValueError, match="classes must not be empty"):
        rha.select_top_prediction([1.0], [])
    with pytest.raises(ValueError, match="confidence_threshold"):
        rha.select_top_prediction([0.5, 0.5, 0.0], classes, confidence_threshold=-0.1)


def test_smooth_activity_predictions_majority_and_recency_tiebreak() -> None:
    assert rha.smooth_activity_predictions([]) == rha.UNCERTAIN_LABEL
    assert rha.smooth_activity_predictions(["walking", "running", "walking"]) == "walking"

    # Tie between walking (count=2, last_idx=2) and running (count=2, last_idx=3)
    # must deterministically pick the most recent label ("running").
    tied = deque(["walking", "running", "walking", "running"], maxlen=6)
    assert rha.smooth_activity_predictions(tied) == "running"


def test_format_activity_banner() -> None:
    assert rha.format_activity_banner("Uncertain", 0.12) == "Uncertain / Idle"
    assert rha.format_activity_banner("running", 0.854) == "running (85.4%)"


def test_build_clip_blob_validation_and_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_cv2, state = _make_fake_cv2([])
    monkeypatch.setattr(rha, "cv2", fake_cv2)

    frames = [np.zeros((100, 120, 3), dtype=np.uint8) for _ in range(4)]
    blob = rha.build_clip_blob(frames, sample_size=112)
    assert blob.shape == (1, 3, 4, 112, 112)
    assert state["blob_calls"] == [
        {
            "count": 4,
            "scalefactor": 1.0,
            "size": (112, 112),
            "mean": rha.KINETICS_MEAN,
            "swapRB": True,
            "crop": True,
        }
    ]

    with pytest.raises(ValueError, match="must not be empty"):
        rha.build_clip_blob([])
    with pytest.raises(ValueError, match="empty or None"):
        rha.build_clip_blob([frames[0], None])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="empty or None"):
        rha.build_clip_blob([np.array([], dtype=np.uint8)])
    with pytest.raises(ValueError, match="sample_size"):
        rha.build_clip_blob(frames, sample_size=0)

    monkeypatch.setattr(rha, "cv2", None)
    with pytest.raises(RuntimeError, match="OpenCV"):
        rha.build_clip_blob(frames)


def test_run_recognition_processes_frames_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")

    param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=video_file,
        sample_duration=2,
        sample_size=64,
        confidence_threshold=0.30,
        smoothing_window=3,
    )

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    fake_cv2, state = _make_fake_cv2(
        [(True, frame), (True, frame), (True, frame), (False, None)],
        logits=np.array([[0.1, 4.0, 0.2]], dtype=np.float32),
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2)

    frames_read = rha.run_recognition(param, display=True)

    assert frames_read == 3
    assert state["resize_calls"] == 3
    # Inference runs only once buffer reaches sample_duration=2 (frames 2 and 3).
    assert len(state["net_inputs"]) == 2  # type: ignore[arg-type]
    assert state["imshow_calls"] == 2
    assert state["released"] is True
    assert state["destroyed"] is True


def test_run_recognition_handles_q_key_and_empty_frame_and_no_display(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")

    param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=video_file,
        sample_duration=2,
        sample_size=64,
    )

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    # Test early exit on 'q' key with display=True
    fake_cv2, state = _make_fake_cv2(
        [(True, frame), (True, frame), (True, frame)],
        wait_key=ord("q"),
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2)
    assert rha.run_recognition(param, display=True) == 2
    assert state["released"] is True
    assert state["destroyed"] is True

    # Test empty ndarray returned with grabbed=True and display=False
    fake_cv2_empty, state_empty = _make_fake_cv2(
        [(True, np.array([], dtype=np.uint8))],
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2_empty)
    assert rha.run_recognition(param, display=False) == 0
    assert state_empty["released"] is True
    assert state_empty["destroyed"] is False


def test_run_recognition_always_cleans_up_on_stream_or_inference_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")

    param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=0,
        sample_duration=1,
    )

    fake_cv2_unopened, state_unopened = _make_fake_cv2([], opened=False)
    monkeypatch.setattr(rha, "cv2", fake_cv2_unopened)
    with pytest.raises(RuntimeError, match="Unable to open"):
        rha.run_recognition(param, display=True)
    assert state_unopened["video_sources"] == [0]
    assert state_unopened["released"] is True
    assert state_unopened["destroyed"] is True

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    fake_cv2_boom, state_boom = _make_fake_cv2(
        [(True, frame)],
        forward_exc=RuntimeError("inference boom"),
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2_boom)
    with pytest.raises(RuntimeError, match="inference boom"):
        rha.run_recognition(param, display=True)
    assert state_boom["released"] is True
    assert state_boom["destroyed"] is True


def test_main_cli_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    fake_cv2, state = _make_fake_cv2([(True, frame), (False, None)])
    monkeypatch.setattr(rha, "cv2", fake_cv2)

    exit_ok = rha.main(
        [
            "--video",
            str(video_file),
            "--model",
            str(model_file),
            "--classes",
            str(classes_file),
            "--no-display",
        ]
    )
    assert exit_ok == 0
    assert state["released"] is True

    # Missing model returns non-zero exit code 1
    exit_missing = rha.main(
        [
            "--video",
            str(video_file),
            "--model",
            str(tmp_path / "does_not_exist.onnx"),
            "--classes",
            str(classes_file),
        ]
    )
    assert exit_missing == 1

    # KeyboardInterrupt returns 130
    def raise_interrupt(*_args: object, **_kwargs: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(rha, "run_recognition", raise_interrupt)
    exit_ctrl_c = rha.main(
        [
            "--camera",
            "0",
            "--model",
            str(model_file),
            "--classes",
            str(classes_file),
        ]
    )
    assert exit_ctrl_c == 130


def test_parameters_rejects_booleans_and_negative_camera_or_stride(
    tmp_path: Path,
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\n", encoding="utf-8")

    with pytest.raises(ValueError, match="sample_duration"):
        rha.Parameters(classes_path=classes_file, sample_duration=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="confidence_threshold"):
        rha.Parameters(classes_path=classes_file, confidence_threshold=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="clip_stride"):
        rha.Parameters(classes_path=classes_file, clip_stride=0)
    with pytest.raises(ValueError, match="clip_stride"):
        rha.Parameters(classes_path=classes_file, clip_stride=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="boolean"):
        rha.Parameters(classes_path=classes_file, video_path=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        rha.Parameters(classes_path=classes_file, video_path=-1)


def test_smooth_predictions_with_confidence_and_banner_validation() -> None:
    assert rha.smooth_predictions_with_confidence([]) == (rha.UNCERTAIN_LABEL, 0.0)

    label, conf = rha.smooth_predictions_with_confidence(
        [("walking", 0.80), ("walking", 0.90), ("Uncertain", 0.12)]
    )
    assert label == "walking"
    assert conf == pytest.approx(0.85)

    tied_label, tied_conf = rha.smooth_predictions_with_confidence(
        [("walking", 0.70), ("running", 0.50), ("walking", 0.90), ("running", 0.60)]
    )
    assert tied_label == "running"
    assert tied_conf == pytest.approx(0.55)

    with pytest.raises(ValueError, match="confidence"):
        rha.format_activity_banner("walking", 1.2)
    with pytest.raises(ValueError, match="confidence"):
        rha.format_activity_banner("walking", float("nan"))


def test_pad_clip_frames_and_build_clip_blob_channel_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    f1 = np.zeros((32, 32, 3), dtype=np.uint8)
    f2 = np.ones((32, 32, 3), dtype=np.uint8)

    padded = rha.pad_clip_frames([f1, f2], target_length=4)
    assert len(padded) == 4
    assert padded[0] is f1
    assert padded[1] is f2
    assert padded[2] is f2
    assert padded[3] is f2

    unchanged = rha.pad_clip_frames([f1, f2], target_length=2)
    assert len(unchanged) == 2

    with pytest.raises(ValueError, match="must not be empty"):
        rha.pad_clip_frames([], target_length=2)
    with pytest.raises(ValueError, match="target_length"):
        rha.pad_clip_frames([f1], target_length=0)

    fake_cv2, _ = _make_fake_cv2([])
    monkeypatch.setattr(rha, "cv2", fake_cv2)
    with pytest.raises(ValueError, match="3-channel BGR"):
        rha.build_clip_blob([np.zeros((32, 32), dtype=np.uint8)])
    with pytest.raises(ValueError, match="3-channel BGR"):
        rha.build_clip_blob([np.zeros((32, 32, 4), dtype=np.uint8)])


def test_draw_activity_banner_clamps_width_and_scales_long_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_cv2, state = _make_fake_cv2([])
    monkeypatch.setattr(rha, "cv2", fake_cv2)

    narrow_frame = np.zeros((60, 200, 3), dtype=np.uint8)
    long_text = "passing American football (not in game) (100.0%)"
    rha.draw_activity_banner(narrow_frame, long_text)

    first_rect = state["rectangles"][0]  # type: ignore[index]
    assert first_rect[2][0] <= 199
    text_call = state["texts"][0]  # type: ignore[index]
    assert text_call[4] < 0.75

    with pytest.raises(ValueError, match="empty or None"):
        rha.draw_activity_banner(np.array([], dtype=np.uint8), "walking")


def test_recognize_activity_isolates_clip_buffer_from_banner_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")

    param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=video_file,
        sample_duration=2,
        sample_size=64,
    )

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    fake_cv2, state = _make_fake_cv2(
        [(True, frame), (True, frame), (True, frame), (True, frame), (False, None)]
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2)

    summary = rha.recognize_activity(param, display=True)

    assert summary.frames_read == 4
    assert summary.clips_evaluated == 3
    # Every clip fed to blobFromImages must remain pristine (zeros), not polluted with 255 banner pixels.
    assert state["blob_frame_max_pixels"] == [[0, 0], [0, 0], [0, 0]]


def test_recognize_activity_uses_smoothed_confidence_in_banner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")

    param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=video_file,
        sample_duration=2,
        sample_size=64,
        confidence_threshold=0.50,
        smoothing_window=3,
    )

    walk_logits = np.array([[4.0, 0.0, 0.0]], dtype=np.float32)
    uncertain_logits = np.array([[0.1, 0.0, 0.0]], dtype=np.float32)
    walk_prob = float(rha.compute_softmax_probabilities(walk_logits)[0])

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    fake_cv2, state = _make_fake_cv2(
        [(True, frame), (True, frame), (True, frame), (True, frame), (False, None)],
        logits_sequence=[walk_logits, walk_logits, uncertain_logits],
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2)

    summary = rha.recognize_activity(param, display=False)

    assert summary.clips_evaluated == 3
    assert summary.uncertain_clips == 1
    assert summary.dominant_label == "walking"
    # Final banner must reflect walking's smoothed confidence (~96.5%), not Uncertain's ~35.6%.
    last_text = state["texts"][-1][1]  # type: ignore[index]
    assert last_text == f"walking ({walk_prob * 100:.1f}%)"


def test_recognize_activity_flushes_short_clip_at_eof_and_respects_stride(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")

    # Short video (< sample_duration) flushes once via padding at EOF
    short_param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=video_file,
        sample_duration=5,
        sample_size=64,
    )
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    fake_cv2_short, state_short = _make_fake_cv2(
        [(True, frame), (True, frame), (True, frame), (False, None)]
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2_short)
    short_summary = rha.recognize_activity(short_param, display=True)
    assert short_summary.frames_read == 3
    assert short_summary.clips_evaluated == 1
    assert short_summary.dominant_label == "walking"
    assert state_short["net_inputs"] == [(1, 3, 5, 64, 64)]
    assert state_short["imshow_calls"] == 1

    # Stride=2 evaluates clips at frames 2, 4, 6 while rendering all 5 post-warmup frames
    stride_param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=video_file,
        sample_duration=2,
        sample_size=64,
        clip_stride=2,
    )
    fake_cv2_stride, state_stride = _make_fake_cv2(
        [(True, frame)] * 6 + [(False, None)]
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2_stride)
    stride_summary = rha.recognize_activity(stride_param, display=True)
    assert stride_summary.frames_read == 6
    assert stride_summary.clips_evaluated == 3
    assert state_stride["imshow_calls"] == 5


def test_recognize_activity_output_writer_fps_fallback_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")
    output_file = tmp_path / "nested" / "annotated.mp4"

    param = rha.Parameters(
        classes_path=classes_file,
        model_path=model_file,
        video_path=video_file,
        sample_duration=2,
        sample_size=64,
    )
    frame = np.zeros((48, 64, 3), dtype=np.uint8)

    # Invalid stream FPS (0.0) falls back to DEFAULT_OUTPUT_FPS and cleans up writer
    fake_cv2, state = _make_fake_cv2(
        [(True, frame), (True, frame), (True, frame), (False, None)],
        fps=0.0,
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2)
    summary = rha.recognize_activity(param, display=False, output_path=output_file)
    assert summary.output_path == str(output_file)
    assert state["writer_inits"] == [
        {
            "path": str(output_file),
            "fourcc": 1234,
            "fps": rha.DEFAULT_OUTPUT_FPS,
            "frame_size": rha.FRAME_DISPLAY_SIZE,
        }
    ]
    assert state["written_frames"] == 2
    assert state["writer_released"] is True
    assert state["released"] is True

    # Writer open failure still cleans up VideoCapture
    fake_cv2_fail, state_fail = _make_fake_cv2(
        [(True, frame)],
        writer_opened=False,
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2_fail)
    with pytest.raises(RuntimeError, match="output video writer"):
        rha.recognize_activity(param, display=True, output_path=output_file)
    assert state_fail["writer_released"] is True
    assert state_fail["released"] is True
    assert state_fail["destroyed"] is True

    # Write failure in mid-loop still releases writer and capture
    fake_cv2_write_err, state_write_err = _make_fake_cv2(
        [(True, frame), (True, frame)],
        write_exc=RuntimeError("disk full"),
    )
    monkeypatch.setattr(rha, "cv2", fake_cv2_write_err)
    with pytest.raises(RuntimeError, match="disk full"):
        rha.recognize_activity(param, display=False, output_path=output_file)
    assert state_write_err["writer_released"] is True
    assert state_write_err["released"] is True

    # Directory output path is rejected
    with pytest.raises(ValueError, match="not a directory"):
        rha.recognize_activity(param, display=False, output_path=tmp_path)


def test_main_cli_new_flags_and_invalid_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    classes_file = tmp_path / "classes.txt"
    classes_file.write_text("walking\nrunning\nsitting\n", encoding="utf-8")
    model_file = tmp_path / "model.onnx"
    model_file.write_bytes(b"fake-onnx")
    video_file = tmp_path / "clip.mp4"
    video_file.write_bytes(b"fake-mp4")
    output_file = tmp_path / "out.mp4"

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    fake_cv2, state = _make_fake_cv2([(True, frame)] * 10)
    monkeypatch.setattr(rha, "cv2", fake_cv2)

    exit_code = rha.main(
        [
            "--video",
            str(video_file),
            "--model",
            str(model_file),
            "--classes",
            str(classes_file),
            "--sample-duration",
            "2",
            "--sample-size",
            "64",
            "--smoothing-window",
            "3",
            "--stride",
            "2",
            "--max-frames",
            "4",
            "--output",
            str(output_file),
            "--no-display",
        ]
    )
    assert exit_code == 0
    assert len(state["net_inputs"]) == 2  # type: ignore[arg-type]
    assert state["written_frames"] == 3
    assert state["writer_released"] is True

    exit_bad_camera = rha.main(
        [
            "--camera",
            "-1",
            "--model",
            str(model_file),
            "--classes",
            str(classes_file),
        ]
    )
    assert exit_bad_camera == 1
