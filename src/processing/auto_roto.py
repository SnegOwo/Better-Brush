"""Pure planning for desktop Auto-Roto: find every subject, track them all.

Detection is deliberately plain (grid probe / text prompt, then the area,
confidence, border and overlap gates from :mod:`src.engine.auto_subject`)
so it is unit-testable without a GPU. Propagation lives in
``AutoRotoWorker``; this module only decides *what* to track.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.engine.auto_subject import (
    _BACKGROUND_EDGE,
    MAX_AREA_RATIO,
    MIN_AREA_RATIO,
    MIN_CONFIDENCE,
    contained_fraction,
    detect_face_center,
    grid_points,
    iou,
    make_candidate,
)
from src.processing.video_reader import VideoReader

logger = logging.getLogger(__name__)

_NMS_IOU = 0.5
_NESTED_CONTAINED = 0.85
_MATCH_IOU = 0.15
_MATCH_CENTROID_RATIO = 0.12

#: Sentinel for "detect the face centre automatically" (monkeypatchable via
#: the module-level ``detect_face_center``); pass a point or ``None`` to skip.
_FACE_AUTO: Any = object()


@dataclass(frozen=True)
class Detection:
    """One subject mask found on one frame."""

    frame_idx: int
    mask: np.ndarray
    score: float


@dataclass
class AutoRotoTrack:
    """Seeds for one subject across shots: shot first frame -> detection."""

    seeds: dict[int, Detection] = field(default_factory=dict)


@dataclass
class AutoRotoObject:
    """Propagated masks for one subject: frame index -> bool mask."""

    index: int
    masks: dict[int, np.ndarray] = field(default_factory=dict)


@dataclass
class AutoRotoResult:
    """Outcome of an Auto-Roto run (partial when ``cancelled``)."""

    objects: list[AutoRotoObject] = field(default_factory=list)
    cuts: list[int] = field(default_factory=list)
    shots: list[tuple[int, int]] = field(default_factory=list)
    text: str | None = None
    cancelled: bool = False


def shot_ranges_from_cuts(
    cuts: Sequence[int], total_frames: int
) -> list[tuple[int, int]]:
    """Split ``[0, total_frames)`` into ``(first, last)`` shots at *cuts*."""
    total = int(total_frames)
    if total <= 0:
        return []
    ordered = sorted({int(c) for c in cuts or [] if 0 < int(c) < total})
    ranges: list[tuple[int, int]] = []
    start = 0
    for cut in ordered:
        ranges.append((start, cut - 1))
        start = cut
    ranges.append((start, total - 1))
    return ranges


def _result_mask_score(result: Any) -> tuple[np.ndarray, float]:
    if hasattr(result, "mask") and hasattr(result, "score"):
        return np.asarray(result.mask), float(result.score)
    mask, score = result[0], result[1]
    return np.asarray(mask), float(score)


def _safe_iou(a: np.ndarray, b: np.ndarray) -> float:
    if np.asarray(a).shape != np.asarray(b).shape:
        return 0.0
    return iou(np.asarray(a).astype(bool), np.asarray(b).astype(bool))


def _centroid(mask: np.ndarray) -> tuple[float, float] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def _centroid_close(a: np.ndarray, b: np.ndarray) -> bool:
    ca, cb = _centroid(a), _centroid(b)
    if ca is None or cb is None:
        return False
    h, w = a.shape[:2]
    diagonal = float(np.hypot(w, h))
    if diagonal <= 0:
        return False
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])) / diagonal < _MATCH_CENTROID_RATIO


def filter_subject_detections(
    results: Any,
    frame_idx: int,
    shape: Sequence[int],
    max_subjects: int = 6,
) -> list[Detection]:
    """Area-gate and NMS raw mask results into subject detections.

    Greedy NMS by score: a candidate whose IoU with an already kept
    detection exceeds 0.5 is dropped (it is the same subject seen twice).
    """
    if max_subjects <= 0 or not shape or len(shape) < 2:
        return []
    total = float(shape[0] * shape[1])
    if total <= 0:
        return []
    candidates: list[Detection] = []
    for result in results or []:
        mask, score = _result_mask_score(result)
        mask = mask.astype(bool)
        ratio = float(mask.sum()) / total
        if ratio < MIN_AREA_RATIO or ratio > MAX_AREA_RATIO:
            continue
        candidates.append(Detection(int(frame_idx), mask, float(score)))
    candidates.sort(key=lambda det: det.score, reverse=True)
    kept: list[Detection] = []
    for cand in candidates:
        if len(kept) >= max_subjects:
            break
        if any(_safe_iou(cand.mask, other.mask) > _NMS_IOU for other in kept):
            continue
        kept.append(cand)
    return kept


def _nms_candidates(candidates: list[Any], max_subjects: int) -> list[Any]:
    """Greedy NMS + nested-drop over scored candidates (face preferred)."""
    if max_subjects <= 0:
        return []
    ordered = sorted(
        candidates, key=lambda cand: (cand.face_inside, cand.score), reverse=True
    )
    kept: list[Any] = []
    for cand in ordered:
        if len(kept) >= max_subjects:
            break
        duplicate = False
        for other in kept:
            if _safe_iou(cand.mask, other.mask) > _NMS_IOU:
                duplicate = True
                break
            if (
                contained_fraction(cand.mask, other.mask) >= _NESTED_CONTAINED
                or contained_fraction(other.mask, cand.mask) >= _NESTED_CONTAINED
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def detect_subjects(
    frame: np.ndarray,
    frame_idx: int,
    manager: Any,
    text: str | None = None,
    *,
    face_center: tuple[float, float] | None | Any = _FACE_AUTO,
    max_subjects: int = 6,
) -> list[Detection]:
    """Find every subject on one frame (text prompt, or grid probe).

    *face_center* defaults to auto-detection via the module-level
    ``detect_face_center`` (monkeypatchable in tests); pass a point to use
    it directly, or ``None`` to probe without a face seed.
    """
    frame_arr = np.asarray(frame)
    if text is not None and str(text).strip():
        supports = getattr(manager, "supports_text_prompts", False)
        if callable(supports):
            supports = supports()
        if not supports:
            raise RuntimeError(
                "Text prompts require SAM 3.1. Select SAM 3.1 in AI Model "
                "to find a subject by its name."
            )
        results = manager.predict_frame_text(frame_arr, str(text).strip())
        return filter_subject_detections(
            results, frame_idx, frame_arr.shape[:2], max_subjects=max_subjects
        )

    if face_center is _FACE_AUTO:
        face_center = detect_face_center(frame_arr)
    height, width = frame_arr.shape[:2]
    if width < 16 or height < 16:
        return []

    from src.models.sam2_manager import PointPrompt

    prompt_sets = [
        [PointPrompt(x=int(x), y=int(y), label=1)]
        for x, y in grid_points(width, height, steps=4)
    ]
    if face_center is not None:
        fx = int(min(max(float(face_center[0]), 0), width - 1))
        fy = int(min(max(float(face_center[1]), 0), height - 1))
        prompt_sets.append([PointPrompt(x=fx, y=fy, label=1)])

    batches = manager.predict_frame_multi(
        frame_arr, prompt_sets, multimask_output=True
    )
    candidates: list[Any] = []
    for batch in batches or []:
        for result in batch or []:
            mask, sam_score = _result_mask_score(result)
            cand = make_candidate(mask, sam_score, face_center)
            if cand is None:
                continue
            if cand.score < MIN_CONFIDENCE:
                continue
            if cand.border_ratio > _BACKGROUND_EDGE:
                continue
            candidates.append(cand)

    kept = _nms_candidates(candidates, max_subjects)
    detections = [
        Detection(int(frame_idx), cand.mask, float(cand.score)) for cand in kept
    ]
    detections.sort(key=lambda det: det.score, reverse=True)
    return detections


def detect_shot_subjects(
    video_path: str | Path,
    shots: Sequence[tuple[int, int]],
    manager: Any,
    text: str | None = None,
    progress_cb: Any = None,
    cancel_event: threading.Event | None = None,
) -> list[tuple[tuple[int, int], list[Detection]]]:
    """Detect subjects on the first frame of each shot (one reader)."""
    reader = VideoReader(video_path)
    results: list[tuple[tuple[int, int], list[Detection]]] = []
    try:
        shot_list = list(shots)
        for index, shot in enumerate(shot_list):
            if cancel_event is not None and cancel_event.is_set():
                break
            first, last = int(shot[0]), int(shot[1])
            frame = reader.read_frame(first)
            detections = (
                detect_subjects(frame, first, manager, text=text)
                if frame is not None
                else []
            )
            results.append(((first, last), detections))
            if progress_cb is not None:
                progress_cb("Detecting subjects", index + 1, len(shot_list))
    finally:
        reader.close()
    return results


def plan_tracks(
    per_shot: Sequence[tuple[tuple[int, int], Sequence[Detection]]],
    max_objects: int = 6,
) -> list[AutoRotoTrack]:
    """Match per-shot detections into subject tracks.

    A detection joins the seedless-for-this-shot track whose latest seed
    overlaps it most (IoU >= 0.15, or centroid within 0.12 of the frame
    diagonal); otherwise it starts a new track while under *max_objects*.
    """
    tracks: list[AutoRotoTrack] = []
    for shot, detections in per_shot or []:
        shot_first = int(shot[0])
        for det in detections or []:
            best: AutoRotoTrack | None = None
            best_iou = -1.0
            for track in tracks:
                if not track.seeds or shot_first in track.seeds:
                    continue
                latest = track.seeds[max(track.seeds)]
                cur_iou = _safe_iou(det.mask, latest.mask)
                eligible = cur_iou >= _MATCH_IOU or _centroid_close(
                    det.mask, latest.mask
                )
                if eligible and cur_iou > best_iou:
                    best = track
                    best_iou = cur_iou
            if best is not None:
                best.seeds[shot_first] = det
            elif len(tracks) < max_objects:
                tracks.append(AutoRotoTrack({shot_first: det}))
    return tracks
