"""Desktop fixes: manual model choice, unfit-model warning, tutorial actions.

Offscreen Qt, following tests/test_text_prompts.py.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtWidgets import QApplication, QMessageBox

from src.hardware.detector import Backend, GPUInfo, HardwareProfile
from src.hardware.profiler import ContentProfile, ModelSize, SAM2Recommendation
from src.ui.components.tutorial_dialog import _STEP_ACTIONS, _STEP_META, _STEPS
from src.ui.main_window import MainWindow

_APP = None


def _app() -> QApplication:
    global _APP
    if _APP is None:
        _APP = QApplication.instance() or QApplication(sys.argv)
    return _APP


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


def _cuda_profile(total_mb: int) -> HardwareProfile:
    gpu = GPUInfo(
        index=0,
        name="Test GPU",
        total_vram_mb=total_mb,
        available_vram_mb=total_mb,
        backend=Backend.CUDA,
        compute_capability=(8, 6),
    )
    return HardwareProfile(
        cpu_name="Test CPU",
        cpu_count_physical=4,
        cpu_count_logical=8,
        ram_total_mb=16_384,
        ram_available_mb=8_192,
        gpus=[gpu],
        best_backend=Backend.CUDA,
        recommended_device="cuda:0",
    )


def test_manual_selection_is_honored_over_auto():
    _app()
    win = MainWindow()
    try:
        win._auto_recommendation = _recommendation(ModelSize.SMALL)
        win._config.recommendation = _recommendation(ModelSize.SAM3_1)
        assert win._active_profile().model is None
        result = win._recommendation_for_active_profile()
        assert result is not None
        assert result.model_size is ModelSize.SAM3_1
    finally:
        win.close()


def test_warn_if_manual_model_unfit_shows_vram_and_sam3(monkeypatch):
    _app()
    from src.hardware.detector import HardwareDetector

    monkeypatch.setattr(
        HardwareDetector, "detect", lambda self: _cuda_profile(8_000)
    )
    monkeypatch.setattr("src.ui.main_window.sam3_is_available", lambda: False)
    captured: list[tuple] = []

    def _fake_warning(*args):
        captured.append(args)

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(_fake_warning))
    win = MainWindow()
    try:
        # MainWindow() already ran real detection; keep a known base label.
        win._lbl_hw.setText("Hardware: test")
        win._warn_if_manual_model_unfit(ModelSize.SAM3_1)

        assert len(captured) == 1
        title, message = captured[0][1], captured[0][2]
        assert title == "Model may not work on this computer"
        assert "15000" in message
        assert "sam3 package is not installed" in message
        assert "needs about 15000" in win._lbl_hw.text()

        win._warn_if_manual_model_unfit(ModelSize.SAM3_1)
        assert win._lbl_hw.text().count("needs about 15000") == 1
        assert win._lbl_hw.text().count("sam3 package is not installed") == 1

        captured.clear()
        win._warn_if_manual_model_unfit(ModelSize.SMALL)
        assert captured == []
    finally:
        win.close()


def test_apply_model_selection_warns_only_for_combo_model(monkeypatch):
    _app()
    win = MainWindow()
    try:
        calls: list[tuple] = []
        monkeypatch.setattr(
            win, "_recommend_now", lambda force_model=None: calls.append(("rec", force_model))
        )
        monkeypatch.setattr(win, "_sync_combos", lambda: calls.append(("sync",)))
        monkeypatch.setattr(
            win,
            "_warn_if_manual_model_unfit",
            lambda forced: calls.append(("warn", forced)),
        )

        sam3_index = next(
            i
            for i in range(win._combo_model.count())
            if win._combo_model.itemData(i) is ModelSize.SAM3_1
        )
        win._combo_model.blockSignals(True)
        win._combo_model.setCurrentIndex(sam3_index)
        win._combo_model.blockSignals(False)
        win._apply_model_selection()
        assert ("warn", ModelSize.SAM3_1) in calls

        calls.clear()
        win._combo_model.blockSignals(True)
        win._combo_model.setCurrentIndex(0)
        win._combo_model.blockSignals(False)
        win._apply_model_selection()
        assert not any(kind == "warn" for kind, *_ in calls)
    finally:
        win.close()


def test_tutorial_steps_and_actions_dispatch(monkeypatch):
    _app()
    assert _STEPS[13][0].startswith("14 ·")
    assert _STEPS[14][0].startswith("15 ·")
    assert _STEP_ACTIONS[13] == ("text_segment", "Focus text prompt")
    assert _STEP_ACTIONS[14] == ("auto_roto", "Open Auto-Roto")
    assert 13 in _STEP_META and 14 in _STEP_META

    win = MainWindow()
    try:
        roto_calls: list[bool] = []
        monkeypatch.setattr(win, "_on_auto_roto", lambda: roto_calls.append(True))
        win._handle_tutorial_action("auto_roto")
        assert roto_calls == [True]

        win._handle_tutorial_action("text_segment")
        assert "Text Segment" in win._status.currentMessage()
        win._focus_text_prompt()
        assert "Text Segment" in win._status.currentMessage()
    finally:
        win.close()
