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
    wait_key: int = 0,
    forward_exc: Exception | None = None,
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
        "net_inputs": [],
        "resize_calls": 0,
    }
    frame_iter = iter(frames)

    class FakeVideoCapture:
        def __init__(self, source: object) -> None:
            state["video_sources"].append(source)

        def isOpened(self) -> bool:
            return opened

        def read(self) -> tuple[bool, np.ndarray | None]:
            try:
                return next(frame_iter)
            except StopIteration:
                return False, None

        def release(self) -> None:
            state["released"] = True

    class FakeNet:
        def setInput(self, blob: np.ndarray) -> None:
            state["net_inputs"].append(blob.shape)

        def forward(self) -> np.ndarray:
            if forward_exc is not None:
                raise forward_exc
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
        return np.zeros((len(images), 3, size[1], size[0]), dtype=np.float32)

    def resize(frame: np.ndarray, dsize: tuple[int, int]) -> np.ndarray:
        state["resize_calls"] = int(state["resize_calls"]) + 1
        return np.zeros((dsize[1], dsize[0], 3), dtype=frame.dtype)

    def rectangle(*args: object) -> None:
        state["rectangles"].append(args)

    def put_text(*args: object) -> None:
        state["texts"].append(args)

    def imshow(_title: str, _frame: np.ndarray) -> None:
        state["imshow_calls"] = int(state["imshow_calls"]) + 1

    def wait_key_fn(_delay: int) -> int:
        return wait_key

    def destroy_all_windows() -> None:
        state["destroyed"] = True

    fake_cv2 = SimpleNamespace(
        FONT_HERSHEY_SIMPLEX=0,
        dnn=SimpleNamespace(
            readNet=lambda model: FakeNet(),
            blobFromImages=blob_from_images,
        ),
        VideoCapture=FakeVideoCapture,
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
