"""Tests for SAM 3.1 text prompts: manager, worker and main-window glue.

Everything runs against fakes (no GPU, no ``sam3`` checkpoint); the Qt parts
use the offscreen platform like the other GUI tests.

Run with:
    python -m pytest tests/test_text_prompts.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QMessageBox

from src.hardware.detector import Backend
from src.hardware.profiler import ContentProfile, ModelSize, SAM2Recommendation
from src.models.sam2_manager import MaskResult, PointPrompt, SAM2Manager
from src.models.sam3_adapter import Sam3ImageAdapter
from src.processing.inference_worker import InferenceWorker
from src.ui.main_window import MainWindow

_APP = None

_H, _W = 40, 60


def _app() -> QApplication:
    global _APP
    if _APP is None:
        _APP = QApplication.instance() or QApplication(sys.argv)
    return _APP


def _frame() -> np.ndarray:
    return np.zeros((_H, _W, 3), dtype=np.uint8)


def _recommendation(model_size: ModelSize) -> SAM2Recommendation:
    return SAM2Recommendation(
        model_size=model_size,
        model_config="test",
        checkpoint_url="",
        device="cpu",
        backend=Backend.CPU,
        mixed_precision=False,
        content_profile=ContentProfile.OBJECT,
        num_mask_tokens=3,
        pred_iou_thresh=0.0,
        stability_score_offset=0.0,
        max_frames_in_memory=0,
        offload_state_to_cpu=False,
        offload_video_to_cpu=False,
        user_message="",
    )


def _mask_box(x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    mask = np.zeros((_H, _W), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


class FakeTextAdapter(Sam3ImageAdapter):
    """SAM3 adapter stand-in returning fixed text-prompt candidates."""

    def __init__(self, masks: np.ndarray, scores: np.ndarray) -> None:
        super().__init__(device="cpu")
        self._candidate_masks = masks
        self._candidate_scores = scores
        self.seen_frame: np.ndarray | None = None
        self.seen_text: str | None = None

    def set_image(self, frame):
        self.seen_frame = frame
        return {}

    def predict_text(self, text):
        self.seen_text = text
        boxes = np.zeros((len(self._candidate_scores), 4), dtype=np.float32)
        return self._candidate_masks, self._candidate_scores, boxes


class FakeSamManager:
    """Records which InferenceWorker path ran."""

    def __init__(self) -> None:
        self.text_calls: list[tuple] = []
        self.point_calls: list[tuple] = []
        self.mask_calls: list[tuple] = []

    def predict_frame_text(self, frame, text):
        self.text_calls.append((frame, text))
        return [MaskResult(mask=_mask_box(0, 0, 5, 5), score=0.8)]

    def predict_frame(self, frame, points, multimask_output=False):
        self.point_calls.append((frame, points))
        return [MaskResult(mask=_mask_box(0, 0, 5, 5), score=0.6)]

    def predict_frame_from_mask(self, frame, mask, extra_points=None):
        self.mask_calls.append((frame, mask))
        return [MaskResult(mask=mask, score=0.7)]


# --------------------------------------------------------------------- #
# SAM2Manager.predict_frame_text
# --------------------------------------------------------------------- #
def test_manager_rejects_text_prompts_for_sam2_before_loading(monkeypatch):
    manager = SAM2Manager(_recommendation(ModelSize.TINY))
    loaded: list[bool] = []
    monkeypatch.setattr(
        manager, "load_image_predictor", lambda: loaded.append(True)
    )

    assert manager.supports_text_prompts is False
    with pytest.raises(RuntimeError, match="SAM 3.1"):
        manager.predict_frame_text(_frame(), "the guitarist")
    assert loaded == []


def test_manager_supports_text_prompts_for_sam3_1():
    manager = SAM2Manager(_recommendation(ModelSize.SAM3_1))
    assert manager.supports_text_prompts is True


def test_manager_rejects_empty_text_before_loading(monkeypatch):
    manager = SAM2Manager(_recommendation(ModelSize.SAM3_1))
    loaded: list[bool] = []
    monkeypatch.setattr(
        manager, "load_image_predictor", lambda: loaded.append(True)
    )

    with pytest.raises(ValueError):
        manager.predict_frame_text(_frame(), "   ")
    assert loaded == []


def test_manager_predict_frame_text_returns_mask_results():
    masks = np.stack([_mask_box(0, 0, 5, 5), _mask_box(10, 10, 20, 20)])
    scores = np.array([0.4, 0.9], dtype=np.float32)
    fake = FakeTextAdapter(masks, scores)
    manager = SAM2Manager(_recommendation(ModelSize.SAM3_1))
    manager._image_predictor = fake
    frame = _frame()

    results = manager.predict_frame_text(frame, "  the guitarist  ")

    assert fake.seen_frame is frame
    assert fake.seen_text == "the guitarist"
    assert len(results) == 2
    np.testing.assert_array_equal(results[0].mask, masks[0])
    assert results[0].mask.dtype == bool
    assert results[0].score == pytest.approx(0.4)
    assert results[1].score == pytest.approx(0.9)
    assert all(result.logits is None for result in results)


def test_manager_predict_frame_text_requires_sam3_predictor():
    manager = SAM2Manager(_recommendation(ModelSize.SAM3_1))
    manager._image_predictor = object()

    with pytest.raises(RuntimeError, match="SAM 3.1 image predictor"):
        manager.predict_frame_text(_frame(), "the guitarist")


# --------------------------------------------------------------------- #
# InferenceWorker text mode
# --------------------------------------------------------------------- #
def test_inference_worker_text_mode_emits_results():
    _app()
    fake = FakeSamManager()
    worker = InferenceWorker(
        _recommendation(ModelSize.SAM3_1), sam_manager=fake  # type: ignore[arg-type]
    )
    emitted: list[object] = []
    worker.finished.connect(emitted.append)
    frame = _frame()

    worker.set_task_text(frame, "the guitarist")
    assert worker._text == "the guitarist"
    worker.run()

    assert fake.text_calls == [(frame, "the guitarist")]
    assert fake.point_calls == []
    assert len(emitted) == 1
    assert isinstance(emitted[0], list)
    assert emitted[0][0].score == pytest.approx(0.8)


def test_inference_worker_set_task_resets_text_mode():
    _app()
    fake = FakeSamManager()
    worker = InferenceWorker(
        _recommendation(ModelSize.SAM3_1), sam_manager=fake  # type: ignore[arg-type]
    )
    emitted: list[object] = []
    worker.finished.connect(emitted.append)
    frame = _frame()

    worker.set_task_text(frame, "the guitarist")
    worker.set_task(frame, [PointPrompt(x=5, y=5, label=1)])
    assert worker._text is None
    worker.run()

    assert fake.text_calls == []
    assert len(fake.point_calls) == 1


def test_inference_worker_set_task_mask_resets_text_mode():
    _app()
    fake = FakeSamManager()
    worker = InferenceWorker(
        _recommendation(ModelSize.SAM3_1), sam_manager=fake  # type: ignore[arg-type]
    )
    emitted: list[object] = []
    worker.finished.connect(emitted.append)
    frame = _frame()
    mask = _mask_box(0, 0, 8, 8)

    worker.set_task_text(frame, "the guitarist")
    worker.set_task_mask(frame, mask)
    assert worker._text is None
    worker.run()

    assert fake.text_calls == []
    assert fake.mask_calls == [(frame, mask)]


# --------------------------------------------------------------------- #
# MainWindow glue (offscreen)
# --------------------------------------------------------------------- #
def test_text_prompt_widgets_exist():
    _app()
    win = MainWindow()
    try:
        assert win._edit_text_prompt.placeholderText() == (
            "Or find by text (SAM 3.1): e.g. the guitarist"
        )
        assert win._btn_text_segment.text() == "Text Segment"
    finally:
        win.close()


def test_on_text_segment_finished_applies_best_mask():
    _app()
    win = MainWindow()
    try:
        best = _mask_box(10, 10, 25, 25)
        win._pending_text_prompt = "the guitarist"
        win._on_text_segment_finished(
            [
                MaskResult(mask=_mask_box(0, 0, 4, 4), score=0.2),
                MaskResult(mask=best, score=0.9),
            ]
        )

        np.testing.assert_array_equal(win._masks[win._current_frame_idx], best)
        assert win._current_frame_idx in win._keyframes
        assert "2 match" in win._status.currentMessage()
        assert win._pending_text_prompt is None
    finally:
        win.close()


def test_on_text_segment_finished_no_match_informs(monkeypatch):
    _app()
    captured: list[tuple] = []

    def _fake_information(*args):
        captured.append(args)

    monkeypatch.setattr(QMessageBox, "information", staticmethod(_fake_information))
    win = MainWindow()
    try:
        win._pending_text_prompt = "the guitarist"
        win._on_text_segment_finished([])

        assert captured, "QMessageBox.information was not shown"
        args = captured[0]
        assert args[1] == "No match"
        assert "the guitarist" in args[2]
        assert win._current_frame_idx not in win._masks
    finally:
        win.close()


def test_run_text_segmentation_warns_without_sam3(monkeypatch):
    _app()
    captured: list[tuple] = []

    def _fake_warning(*args):
        captured.append(args)

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(_fake_warning))
    win = MainWindow()
    try:
        tiny = _recommendation(ModelSize.TINY)
        win._config.recommendation = tiny
        win._recommendation_for_active_profile = lambda: tiny  # type: ignore[method-assign]
        win._frame_buffer = object()  # type: ignore[assignment]
        win._edit_text_prompt.setText("the guitarist")

        win._run_text_segmentation()

        assert captured, "QMessageBox.warning was not shown"
        assert any("SAM 3.1" in str(arg) for call in captured for arg in call)
        assert win._inference_worker is None
    finally:
        win._frame_buffer = None  # the stub above has no close()
        win.close()
