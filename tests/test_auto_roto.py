"""Tests for desktop Auto-Roto: planning helpers, worker, dialog, glue.

Everything runs against fakes (no GPU, no mediapipe, no scenedetect); the
Qt parts use the offscreen platform like the other GUI tests.

Run with:
    python -m pytest tests/test_auto_roto.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch
from PySide6.QtWidgets import QApplication, QLineEdit, QMessageBox, QPushButton

from src.hardware.detector import Backend
from src.hardware.profiler import ContentProfile, ModelSize, SAM2Recommendation
from src.models.sam2_manager import MaskResult, SAM2Manager
from src.processing import auto_roto, inference_worker
from src.processing.auto_roto import (
    AutoRotoObject,
    AutoRotoResult,
    Detection,
    detect_shot_subjects,
    detect_subjects,
    filter_subject_detections,
    plan_tracks,
    shot_ranges_from_cuts,
)
from src.processing.inference_worker import AutoRotoWorker
from src.ui.components.auto_roto_dialog import AutoRotoDialog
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


def _mask_box(x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    mask = np.zeros((_H, _W), dtype=bool)
    mask[y1:y2, x1:x2] = True
    return mask


def _recommendation(model_size: ModelSize = ModelSize.TINY) -> SAM2Recommendation:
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


def _install_fake_reader(monkeypatch, reads: list[int]) -> None:
    class FakeReader:
        def __init__(self, path):
            self.path = path

        def read_frame(self, idx):
            reads.append(int(idx))
            return _frame()

        def close(self):
            pass

    monkeypatch.setattr(auto_roto, "VideoReader", FakeReader)
    monkeypatch.setattr(auto_roto, "detect_face_center", lambda frame: None)


# --------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------- #
def test_shot_ranges_from_cuts():
    assert shot_ranges_from_cuts([], 10) == [(0, 9)]
    assert shot_ranges_from_cuts([5], 10) == [(0, 4), (5, 9)]
    assert shot_ranges_from_cuts([5, 5, 0, 10, -3, 3], 10) == [
        (0, 2),
        (3, 4),
        (5, 9),
    ]
    assert shot_ranges_from_cuts([5], 0) == []


def test_filter_subject_detections_nms_area_gate_and_cap():
    a = _mask_box(0, 0, 10, 10)
    a_dup = _mask_box(1, 0, 11, 10)  # IoU 90/110 > 0.5 vs a
    b = _mask_box(20, 0, 30, 10)
    c = _mask_box(40, 20, 50, 30)
    results = [
        MaskResult(mask=b, score=0.7),
        MaskResult(mask=a_dup, score=0.8),
        MaskResult(mask=_mask_box(0, 20, 2, 22), score=0.99),  # too small
        MaskResult(mask=_mask_box(0, 0, 50, 39), score=0.95),  # too large
        MaskResult(mask=a, score=0.9),
        MaskResult(mask=c, score=0.6),
    ]

    detections = filter_subject_detections(results, 7, (_H, _W))

    assert [det.score for det in detections] == [0.9, 0.7, 0.6]
    assert all(det.frame_idx == 7 for det in detections)
    np.testing.assert_array_equal(detections[0].mask, a)

    capped = filter_subject_detections(results, 7, (_H, _W), max_subjects=2)
    assert [det.score for det in capped] == [0.9, 0.7]


def test_detect_subjects_text_requires_sam3():
    class FakeManager:
        supports_text_prompts = False

        def __init__(self):
            self.text_calls = []

        def predict_frame_text(self, frame, text):
            self.text_calls.append(text)
            return []

    fake = FakeManager()

    with pytest.raises(RuntimeError, match="SAM 3.1"):
        detect_subjects(_frame(), 0, fake, text="the guitarist")
    assert fake.text_calls == []


def test_detect_subjects_text_path_filters_and_sorts():
    a = _mask_box(0, 0, 10, 10)
    b = _mask_box(20, 0, 30, 10)

    class FakeManager:
        supports_text_prompts = True

        def __init__(self):
            self.text_calls = []

        def predict_frame_text(self, frame, text):
            self.text_calls.append((frame, text))
            return [
                MaskResult(mask=b, score=0.7),
                MaskResult(mask=_mask_box(1, 0, 11, 10), score=0.8),
                MaskResult(mask=a, score=0.9),
            ]

    fake = FakeManager()
    frame = _frame()

    detections = detect_subjects(frame, 3, fake, text="  the guitarist  ")

    assert fake.text_calls == [(frame, "the guitarist")]
    assert [det.score for det in detections] == [0.9, 0.7]
    assert all(det.frame_idx == 3 for det in detections)


def test_detect_subjects_auto_finds_subjects_and_drops_background(monkeypatch):
    monkeypatch.setattr(
        auto_roto, "detect_face_center", lambda frame: (15.0, 15.0)
    )
    subject_a = _mask_box(10, 10, 25, 25)
    subject_b = _mask_box(35, 5, 50, 20)
    background = np.ones((_H, _W), dtype=bool)
    background[subject_a] = False
    background[subject_b] = False
    background[28:33, 5:55] = False  # keep area under the gate, edge still full
    nested = _mask_box(12, 12, 20, 20)

    class FakeManager:
        def __init__(self):
            self.multi_calls = []

        def predict_frame_multi(self, frame, prompt_sets, multimask_output=True):
            self.multi_calls.append((prompt_sets, multimask_output))
            first = [
                MaskResult(mask=background, score=0.99),
                MaskResult(mask=nested, score=0.8),
                MaskResult(mask=subject_b, score=0.9),
                MaskResult(mask=subject_a, score=1.0),
            ]
            return [first] + [[] for _ in prompt_sets[1:]]

    fake = FakeManager()

    detections = detect_subjects(_frame(), 0, fake)

    assert len(detections) == 2
    np.testing.assert_array_equal(detections[0].mask, subject_a)
    np.testing.assert_array_equal(detections[1].mask, subject_b)
    prompt_sets, multimask = fake.multi_calls[0]
    assert multimask is True
    assert len(prompt_sets) == 17  # 4x4 grid + face point
    assert any(
        point.x == 15 and point.y == 15 for batch in prompt_sets for point in batch
    )


def test_plan_tracks_matches_by_overlap_centroid_and_caps():
    def det(frame_idx, mask):
        return Detection(frame_idx=frame_idx, mask=mask, score=0.9)

    a = _mask_box(0, 0, 10, 10)
    b = _mask_box(30, 0, 40, 10)
    a2 = _mask_box(2, 0, 12, 10)  # overlaps a
    c = _mask_box(50, 20, 60, 30)  # new subject in shot 2
    b3 = _mask_box(38, 0, 48, 10)  # IoU < 0.15 vs b, centroid close
    d = _mask_box(20, 20, 30, 30)  # unmatched, over the cap

    tracks = plan_tracks(
        [
            ((0, 9), [det(0, a), det(0, b)]),
            ((10, 19), [det(10, a2), det(10, c)]),
            ((20, 29), [det(20, b3), det(20, d)]),
        ],
        max_objects=3,
    )

    assert len(tracks) == 3
    assert set(tracks[0].seeds) == {0, 10}
    assert set(tracks[1].seeds) == {0, 20}
    assert set(tracks[2].seeds) == {10}


def test_detect_shot_subjects_reads_first_frame_of_each_shot(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    subject = _mask_box(0, 0, 10, 10)

    class FakeManager:
        supports_text_prompts = True

        def predict_frame_text(self, frame, text):
            return [MaskResult(mask=subject, score=0.9)]

    results = detect_shot_subjects(
        "clip.mp4", [(0, 9), (10, 19)], FakeManager(), text="the guitarist"
    )

    assert reads == [0, 10]
    assert [shot for shot, _dets in results] == [(0, 9), (10, 19)]
    assert all(dets[0].frame_idx == shot[0] for shot, dets in results)


# --------------------------------------------------------------------- #
# AutoRotoWorker
# --------------------------------------------------------------------- #
class FakeAutoRotoManager:
    """Detection + video fake recording every call the worker makes."""

    def __init__(
        self,
        *,
        supports: bool = True,
        multi_object_tracking: bool = True,
        shot_masks: list[list[np.ndarray]] | None = None,
        text_masks: list[np.ndarray] | None = None,
        propagate_exc: BaseException | None = None,
        cancel_after_first_propagate: bool = False,
        omit_seed: bool = False,
        extra_frame: bool = False,
    ) -> None:
        self.supports_text_prompts = supports
        self.supports_multi_object_tracking = bool(multi_object_tracking)
        self.shot_masks = shot_masks or []
        self.text_masks = text_masks or []
        self.propagate_exc = propagate_exc
        self.cancel_after_first_propagate = cancel_after_first_propagate
        self.omit_seed = omit_seed
        self.extra_frame = extra_frame
        self.calls: list[tuple] = []
        self.text_calls: list[tuple] = []
        self.multi_calls = 0
        self._seeds: dict[int, np.ndarray] = {}

    def predict_frame_multi(self, frame, prompt_sets, multimask_output=True):
        self.calls.append(("predict_frame_multi",))
        index = min(self.multi_calls, max(0, len(self.shot_masks) - 1))
        self.multi_calls += 1
        masks = self.shot_masks[index] if self.shot_masks else []
        first = [MaskResult(mask=mask, score=0.9) for mask in masks]
        return [first] + [[] for _ in list(prompt_sets)[1:]]

    def predict_frame_text(self, frame, text):
        self.text_calls.append((frame, text))
        self.calls.append(("predict_frame_text", text))
        return [MaskResult(mask=mask, score=0.9) for mask in self.text_masks]

    def init_video(self, path, progress_cb=None):
        self.calls.append(("init_video", str(path)))
        self._seeds = {}
        if progress_cb is not None:
            progress_cb(1, 1)

    def reset_tracking_state(self):
        self.calls.append(("reset_tracking_state",))
        self._seeds = {}

    def add_mask_to_video(self, frame_idx, obj_id, mask):
        self.calls.append(("add_mask", int(frame_idx), int(obj_id)))
        self._seeds[int(obj_id)] = np.asarray(mask).astype(bool)

    def propagate_in_video(
        self, start_frame_idx, max_frames, on_frame=None, cancel_event=None
    ):
        self.calls.append(
            ("propagate", int(start_frame_idx), int(max_frames))
        )
        if self.propagate_exc is not None:
            raise self.propagate_exc
        assert self._seeds
        entries = []
        for frame_idx in range(start_frame_idx, start_frame_idx + max_frames):
            if not (self.omit_seed and frame_idx == start_frame_idx):
                for obj_id in sorted(self._seeds):
                    mask = self._seeds[obj_id].copy()
                    entries.append((frame_idx, obj_id, mask, np.array([1.0])))
                    if on_frame is not None:
                        on_frame(frame_idx, obj_id, mask)
            if (
                self.cancel_after_first_propagate
                and frame_idx == start_frame_idx
                and cancel_event is not None
            ):
                cancel_event.set()
        if self.extra_frame:
            frame_idx = start_frame_idx + max_frames
            for obj_id in sorted(self._seeds):
                entries.append(
                    (frame_idx, obj_id, self._seeds[obj_id].copy(), np.array([1.0]))
                )
        return entries

    def reset_video_state(self):
        self.calls.append(("reset_video_state",))


def _make_worker(fake, *, cuts=(10,), text=None, total=20):
    _app()
    worker = AutoRotoWorker(_recommendation(), fake)  # type: ignore[arg-type]
    emitted: list[object] = []
    worker.finished.connect(emitted.append)
    worker.set_task(
        "clip.mp4",
        total_frames=total,
        cuts=list(cuts) if cuts is not None else None,
        text=text,
    )
    return worker, emitted


def _object_with_seed(result, seed: np.ndarray) -> AutoRotoObject:
    for obj in result.objects:
        for mask in obj.masks.values():
            if np.array_equal(mask, seed):
                return obj
    raise AssertionError("no object carries the expected seed mask")


def test_worker_tracks_each_subject_per_shot_and_always_seeds(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    subject_a = _mask_box(5, 5, 15, 15)
    subject_a2 = _mask_box(7, 5, 17, 15)
    subject_b = _mask_box(35, 5, 45, 15)
    fake = FakeAutoRotoManager(
        shot_masks=[[subject_a, subject_b], [subject_a2, subject_b]],
        omit_seed=True,
        extra_frame=True,
    )
    worker, emitted = _make_worker(fake)

    worker.run()

    assert len(emitted) == 1
    result = emitted[0]
    assert isinstance(result, AutoRotoResult)
    assert result.cuts == [10]
    assert result.shots == [(0, 9), (10, 19)]
    assert result.text is None
    assert result.cancelled is False
    assert reads == [0, 10]
    assert len(result.objects) == 2

    obj_a = _object_with_seed(result, subject_a)
    assert set(obj_a.masks) == set(range(20))  # seed kept, stray dropped
    np.testing.assert_array_equal(obj_a.masks[0], subject_a)
    np.testing.assert_array_equal(obj_a.masks[10], subject_a2)
    obj_b = _object_with_seed(result, subject_b)
    assert set(obj_b.masks) == set(range(20))

    inits = [call for call in fake.calls if call[0] == "init_video"]
    adds = [call for call in fake.calls if call[0] == "add_mask"]
    props = [call for call in fake.calls if call[0] == "propagate"]
    resets = [call for call in fake.calls if call[0] == "reset_tracking_state"]
    assert inits == [("init_video", "clip.mp4")]  # one init for all subjects
    assert resets == [("reset_tracking_state",)] * 2  # per seeded shot
    assert adds == [
        ("add_mask", 0, 1),
        ("add_mask", 0, 2),
        ("add_mask", 10, 1),
        ("add_mask", 10, 2),
    ]
    assert props == [("propagate", 0, 10), ("propagate", 10, 10)]

    worker.unload()
    assert ("reset_video_state",) in fake.calls


def test_worker_skips_shots_without_a_seed(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    subject_a = _mask_box(5, 5, 15, 15)
    subject_a2 = _mask_box(7, 5, 17, 15)
    subject_b = _mask_box(35, 5, 45, 15)
    fake = FakeAutoRotoManager(
        shot_masks=[[subject_a, subject_b], [subject_a2]]
    )
    worker, emitted = _make_worker(fake)

    worker.run()

    result = emitted[0]
    assert isinstance(result, AutoRotoResult)
    obj_a = _object_with_seed(result, subject_a)
    obj_b = _object_with_seed(result, subject_b)
    assert set(obj_b.masks) == set(range(10))
    assert set(obj_a.masks) == set(range(20))
    adds = [call for call in fake.calls if call[0] == "add_mask"]
    # Both seed shot 1 (obj_id = track index + 1); only A reseeds in shot 2.
    assert adds[:2] == [("add_mask", 0, 1), ("add_mask", 0, 2)]
    assert adds[2:] == [("add_mask", 10, obj_a.index + 1)]
    assert ("add_mask", 10, obj_b.index + 1) not in adds
    props = [call for call in fake.calls if call[0] == "propagate"]
    assert props == [("propagate", 0, 10), ("propagate", 10, 10)]
    resets = [call for call in fake.calls if call[0] == "reset_tracking_state"]
    assert resets == [("reset_tracking_state",)] * 2


def test_worker_auto_detects_cuts_when_none_given(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    seen: list[object] = []

    def fake_detect(path, cancel_event=None):
        seen.append((path, cancel_event is not None))
        return [10, 999, 0]

    monkeypatch.setattr(inference_worker, "detect_scene_cuts", fake_detect)
    fake = FakeAutoRotoManager(
        shot_masks=[[_mask_box(5, 5, 15, 15)], [_mask_box(5, 5, 15, 15)]]
    )
    worker, emitted = _make_worker(fake, cuts=None)

    worker.run()

    result = emitted[0]
    assert seen == [("clip.mp4", True)]
    assert isinstance(result, AutoRotoResult)
    assert result.cuts == [10]
    assert result.shots == [(0, 9), (10, 19)]


def test_worker_cancel_emits_partial_result(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    subject_a = _mask_box(5, 5, 15, 15)
    subject_b = _mask_box(35, 5, 45, 15)
    fake = FakeAutoRotoManager(
        shot_masks=[[subject_a, subject_b], [subject_a, subject_b]],
        cancel_after_first_propagate=True,
    )
    worker, emitted = _make_worker(fake)

    worker.run()

    result = emitted[0]
    assert isinstance(result, AutoRotoResult)
    assert result.cancelled is True
    assert worker.cancelled is True
    # Both subjects were seeded in the one propagated shot before cancel.
    assert len(result.objects) == 2
    for obj in result.objects:
        assert set(obj.masks) == set(range(10))
    inits = [call for call in fake.calls if call[0] == "init_video"]
    props = [call for call in fake.calls if call[0] == "propagate"]
    resets = [call for call in fake.calls if call[0] == "reset_tracking_state"]
    adds = [call for call in fake.calls if call[0] == "add_mask"]
    assert len(inits) == 1
    assert props == [("propagate", 0, 10)]
    assert resets == [("reset_tracking_state",)]
    assert adds == [("add_mask", 0, 1), ("add_mask", 0, 2)]


def test_worker_text_without_sam3_emits_runtime_error(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    fake = FakeAutoRotoManager(supports=False)
    worker, emitted = _make_worker(fake, text="the guitarist")

    worker.run()

    assert len(emitted) == 1
    assert isinstance(emitted[0], RuntimeError)
    assert "SAM 3.1" in str(emitted[0])
    assert fake.calls == []
    assert fake.text_calls == []


def test_worker_text_path_tracks_named_subject(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    subject = _mask_box(5, 5, 15, 15)
    fake = FakeAutoRotoManager(text_masks=[subject])
    worker, emitted = _make_worker(fake, text="the guitarist")

    worker.run()

    result = emitted[0]
    assert isinstance(result, AutoRotoResult)
    assert result.text == "the guitarist"
    assert len(result.objects) == 1
    assert set(result.objects[0].masks) == set(range(20))
    assert [text for _frame_arg, text in fake.text_calls] == [
        "the guitarist",
        "the guitarist",
    ]


def test_worker_oom_and_errors_arrive_as_exceptions(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    subject = _mask_box(5, 5, 15, 15)

    oom_fake = FakeAutoRotoManager(
        shot_masks=[[subject]],
        propagate_exc=torch.cuda.OutOfMemoryError("oom"),
    )
    worker, emitted = _make_worker(oom_fake)
    worker.run()
    assert isinstance(emitted[0], RuntimeError)
    assert "GPU memory" in str(emitted[0])

    boom_fake = FakeAutoRotoManager(
        shot_masks=[[subject]], propagate_exc=RuntimeError("boom")
    )
    worker, emitted = _make_worker(boom_fake)
    worker.run()
    assert isinstance(emitted[0], RuntimeError)
    assert str(emitted[0]) == "boom"


def test_manager_supports_multi_object_tracking_and_reset_tracking_state():
    assert (
        SAM2Manager(_recommendation(ModelSize.SMALL)).supports_multi_object_tracking
        is True
    )
    assert (
        SAM2Manager(_recommendation(ModelSize.SAM3_1)).supports_multi_object_tracking
        is False
    )
    assert (
        SAM2Manager(
            _recommendation(ModelSize.EFFICIENTTAM_S)
        ).supports_multi_object_tracking
        is False
    )
    assert (
        SAM2Manager(
            _recommendation(ModelSize.EFFICIENTTAM_TI)
        ).supports_multi_object_tracking
        is False
    )

    manager = SAM2Manager(_recommendation(ModelSize.SMALL))
    # No video state: a no-op (and must not raise).
    manager.reset_tracking_state()

    state = object()
    seen: list[object] = []

    class FakePredictor:
        def reset_state(self, video_state):
            seen.append(video_state)

    manager._video_state = state
    manager._video_predictor = FakePredictor()
    manager.reset_tracking_state()
    assert seen == [state]


def test_worker_sequential_loop_when_multi_object_unsupported(monkeypatch):
    reads: list[int] = []
    _install_fake_reader(monkeypatch, reads)
    subject_a = _mask_box(5, 5, 15, 15)
    subject_a2 = _mask_box(7, 5, 17, 15)
    subject_b = _mask_box(35, 5, 45, 15)
    fake = FakeAutoRotoManager(
        multi_object_tracking=False,
        shot_masks=[[subject_a, subject_b], [subject_a2, subject_b]],
    )
    worker, emitted = _make_worker(fake)

    worker.run()

    result = emitted[0]
    assert isinstance(result, AutoRotoResult)
    assert result.cancelled is False
    assert len(result.objects) == 2
    obj_a = _object_with_seed(result, subject_a)
    assert set(obj_a.masks) == set(range(20))
    np.testing.assert_array_equal(obj_a.masks[10], subject_a2)
    obj_b = _object_with_seed(result, subject_b)
    assert set(obj_b.masks) == set(range(20))

    inits = [call for call in fake.calls if call[0] == "init_video"]
    adds = [call for call in fake.calls if call[0] == "add_mask"]
    props = [call for call in fake.calls if call[0] == "propagate"]
    resets = [call for call in fake.calls if call[0] == "reset_tracking_state"]
    assert inits == [("init_video", "clip.mp4")] * 2  # fresh init per track
    assert resets == []
    assert adds == [
        ("add_mask", 0, 1),
        ("add_mask", 10, 1),
        ("add_mask", 0, 1),
        ("add_mask", 10, 1),
    ]
    assert props == [
        ("propagate", 0, 10),
        ("propagate", 10, 10),
        ("propagate", 0, 10),
        ("propagate", 10, 10),
    ]


# --------------------------------------------------------------------- #
# Dialog + MainWindow glue (offscreen)
# --------------------------------------------------------------------- #
def test_auto_roto_dialog_text():
    _app()
    dialog = AutoRotoDialog(initial_text="  the guitarist ")
    try:
        assert dialog.text() == "the guitarist"
        edit = dialog.findChild(QLineEdit)
        assert edit is not None
        edit.setText("   ")
        assert dialog.text() is None
        buttons = {btn.text() for btn in dialog.findChildren(QPushButton)}
        assert buttons == {"Auto-Roto", "Cancel"}
    finally:
        dialog.close()

    blank = AutoRotoDialog()
    try:
        assert blank.text() is None
    finally:
        blank.close()


def test_auto_roto_widgets_exist():
    _app()
    win = MainWindow()
    try:
        assert win._btn_auto_roto.text() == "Auto-Roto..."
        assert win._auto_roto_worker is None
        assert "Auto-Roto" in win._act_auto_roto.text()
    finally:
        win.close()


def test_on_auto_roto_finished_applies_objects_and_adopts_cuts():
    _app()
    win = MainWindow()
    try:
        mask_a = _mask_box(5, 5, 15, 15)
        mask_b = _mask_box(35, 5, 45, 15)
        first_id = win._objects[0].obj_id

        win._on_auto_roto_finished(
            AutoRotoResult(
                objects=[
                    AutoRotoObject(index=0, masks={0: mask_a, 1: mask_a}),
                    AutoRotoObject(index=1, masks={0: mask_b, 1: mask_b}),
                ],
                cuts=[5],
                shots=[(0, 4), (5, 9)],
                text=None,
                cancelled=False,
            )
        )

        assert len(win._objects) == 2
        assert win._objects[0].obj_id == first_id  # pristine object reused
        assert set(win._objects[0].masks) == {0, 1}
        assert win._objects[0].keyframes == {0, 1}
        assert win._objects[0].points == []
        assert win._objects[0].mattes == {}
        assert win._objects[0].masks[0].dtype == bool
        assert set(win._objects[1].masks) == {0, 1}
        assert win._active_object_id == first_id
        assert win._scene_cuts == [5]
        message = win._status.currentMessage()
        assert "2 subject(s)" in message
        assert "(cancelled)" not in message
    finally:
        win.close()


def test_on_auto_roto_finished_keeps_existing_object_when_not_pristine():
    _app()
    win = MainWindow()
    try:
        existing = _mask_box(1, 1, 6, 6)
        win._objects[0].masks[0] = existing
        win._objects[0].keyframes.add(0)
        new_mask = _mask_box(10, 10, 20, 20)

        win._on_auto_roto_finished(
            AutoRotoResult(
                objects=[AutoRotoObject(index=0, masks={3: new_mask})],
                cuts=[],
                shots=[(0, 9)],
                text=None,
                cancelled=True,
            )
        )

        assert len(win._objects) == 2
        np.testing.assert_array_equal(win._objects[0].masks[0], existing)
        assert set(win._objects[1].masks) == {3}
        assert win._active_object_id == win._objects[1].obj_id
        assert "(cancelled)" in win._status.currentMessage()
    finally:
        win.close()


def test_on_auto_roto_finished_no_subjects_and_error(monkeypatch):
    _app()
    info_calls: list[tuple] = []
    critical_calls: list[tuple] = []
    monkeypatch.setattr(
        QMessageBox, "information", staticmethod(lambda *a: info_calls.append(a))
    )
    monkeypatch.setattr(
        QMessageBox, "critical", staticmethod(lambda *a: critical_calls.append(a))
    )
    win = MainWindow()
    try:
        win._on_auto_roto_finished(
            AutoRotoResult(objects=[], cuts=[5], shots=[(0, 9)])
        )
        assert info_calls
        assert "No subjects found" in str(info_calls[0][2])
        assert len(win._objects) == 1
        assert win._objects[0].masks == {}

        win._on_auto_roto_finished(RuntimeError("boom"))
        assert critical_calls
        assert "boom" in str(critical_calls[0][2])
        assert "Auto-Roto failed" in win._status.currentMessage()
    finally:
        win.close()
