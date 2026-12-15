"""Quick step-by-step tutorial dialog for first-time users."""

from __future__ import annotations

import html

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from src.ui.components.welcome_dialog import logo_pixmap
from src.ui.theme import (
    ACCENT,
    BG_DARK,
    BORDER,
    BORDER_LIGHT,
    TEXT_MUTED,
    TEXT_SECONDARY,
)

_STEPS = [
    (
        "1 · Import a video",
        "Drag and drop a video onto the window, or use File → Open Video (Ctrl+O).",
    ),
    (
        "2 · Choose a Preset (AMV / Human / Object)",
        (
            "In the Content panel, pick a preset that matches your footage:\n"
            "• AMV — anime / cartoon outlines, emphasises hard edges.\n"
            "• Human — faces and people, preserves skin detail.\n"
            "• Object — general objects, good starting point for anything."
        ),
    ),
    (
        "3 · Add points on your subject",
        (
            "With the Points tool, left-click places a green marker (include) on the "
            "subject you want to cut out. Right-click places a red marker (exclude) "
            "on stuff SAM 2 should ignore."
        ),
    ),
    (
        "4 · Create the first mask",
        (
            "Press Segment Frame. SAM 2 turns your points into a crisp alpha matte "
            "for the current frame. Or type a subject in the Segment panel's text "
            "box and press Text Segment (requires SAM 3.1)."
        ),
    ),
    (
        "5 · Propagate across the timeline",
        (
            "Use the Prop buttons (◀ Prop / Prop ▶) to step one frame at a time, "
            "or click Propagate to End to extend the mask through the entire video. "
            "Post-process masks then cleans edges and reduces flicker; adjust Edge "
            "smoothness or press Apply to re-run the current shot. If the sky is included, "
            "right-click it before re-segmenting. Per-shot profiles can override these settings."
        ),
    ),
    (
        "6 · Fix edges and color spill",
        (
            "Open Inspect → Shot Profiles (Ctrl+Shift+P) for the current shot.\n"
            "Leave Edge softness at 2 — it anti-aliases the exported matte, which "
            "is what stops edges looking like a staircase, and removes the "
            "background colour from edge pixels.\n"
            "For a colour fringe, set Spill cleaner to Despill or Alpha key, press "
            "Pick, then click the fringe on the preview inside the dialog. Press Set "
            "Area and drag a box to clean only part of frame, or Protect to shield a "
            "box — use that when something on the subject is genuinely the spill "
            "colour, like blue hair under a blue sky.\n"
            "Tick Fix colour cast only if the tint is unwanted light; it will "
            "neutralise an intentional backdrop, and needs a small Area box over the "
            "background to work from."
        ),
    ),
    (
        "7 · Refine with the brush",
        (
            "Press B to switch to the Brush tool: paint to add to the mask. "
            "Hold Shift while painting to erase. Use [ and ] to resize the brush. "
            "Space or P plays and pauses the clip."
        ),
    ),
    (
        "8 · Export and save",
        (
            "Ctrl+E opens the export dialog — H.264 MP4 with a solid "
            "background (green-screen, blue, etc.) is great for compositing. "
            "Ctrl+S saves your project, keeping every point and mask for later."
        ),
    ),
    (
        "9 · Library & recode",
        (
            "File → Media Library (Ctrl+L) shows all your exports. "
            "Right-click any video to recode it to a different format (MP4 → MOV ProRes, "
            "WebM, etc.) without re-rendering the mask."
        ),
    ),
    (
        "10 · Inspect matte quality",
        (
            "Open Inspect → Matte QC Inspector (Ctrl+Shift+M) after creating a mask. "
            "The left pane shows the untouched source frame; the right pane shows the current "
            "matte with QC overlays for hair/detail, background spill, holes, and edge flicker. "
            "Link views mirrors zoom and panning, while QC Coach answers typed complaints and "
            "suggests settings you can apply to the current shot."
        ),
    ),
    (
        "11 · Set a shot profile",
        (
            "Open Inspect → Shot Profiles (Ctrl+Shift+P) and choose the current "
            "object/shot. Give that shot its own model, edge smoothness, temporal "
            "cleanup, detail preservation, edge softness and colour-spill settings, "
            "or make the profile the object default. The colour controls live in the "
            "same dialog, with a preview of the current frame so you can sample and "
            "draw boxes without leaving it."
        ),
    ),
    (
        "12 · Check GPU headroom",
        (
            "In the right-side Hardware section or Inspect menu (Ctrl+Shift+G), choose Open "
            "Performance Monitor to see live GPU use, VRAM, temperature, thermal pressure, an "
            "estimated render time, and a warning before a model is likely to run out of memory. "
            "The AI Model list also warns when a manually picked model needs more VRAM than "
            "your GPU has; SAM 3.1 additionally needs the optional sam3 package, the gated "
            "facebook/sam3.1 checkpoint and a CUDA GPU with about 15 GB VRAM."
        ),
    ),
    (
        "13 · Queue and recover work",
        (
            "Export → Batch Render Queue saves multiple .bbproj projects, presets, progress, and "
            "destinations between sessions. Pause, resume, or retry failed renders. Inspect → "
            "Version History (Ctrl+Shift+H) keeps recoverable checkpoints; Create Checkpoint "
            "saves one manually."
        ),
    ),
    (
        "14 · Find a subject by text (SAM 3.1)",
        (
            "Type a subject such as \"the guitarist\" in the Segment panel's text box and "
            "press Text Segment. SAM 3.1 finds the best matching subject on the current "
            "frame and applies that mask for you — no points needed. This requires SAM 3.1 "
            "(its AI Model entry, the optional sam3 package and the gated checkpoint); "
            "with any other model, place points and use Segment Frame instead."
        ),
    ),
    (
        "15 · Let Auto-Roto do the clip",
        (
            "Press Auto-Roto… in the Segment panel (also under the Export menu). Leave "
            "the subject blank to find every subject in each shot with the current model, "
            "or type a name to run SAM 3.1 text prompts for that subject instead. "
            "Auto-Roto creates one object per subject and tracks them through the clip. "
            "On a laptop GPU it can take minutes; you can cancel and partial results are kept."
        ),
    ),
]

_STEP_ACTIONS: dict[int, tuple[str, str]] = {
    0: ("open_video", "Open video…"),
    3: ("segment", "Segment current frame"),
    4: ("propagate", "Propagate to end"),
    7: ("export", "Open export dialog"),
    8: ("library", "Open media library"),
    9: ("matte_qc", "Open Matte QC Inspector"),
    10: ("shot_profiles", "Open Shot Profiles"),
    11: ("gpu_monitor", "Open Performance Monitor"),
    12: ("queue", "Open Batch Render Queue"),
    13: ("text_segment", "Focus text prompt"),
    14: ("auto_roto", "Open Auto-Roto"),
}


#: Per-step callout: (where to click, shortcut or hint shown on hover).
_STEP_META: dict[int, tuple[str, str]] = {
    0: ("Drag onto the window, or File → Open Video", "Ctrl+O"),
    1: ("Right sidebar → Content", "AMV / Human / Object"),
    2: ("Canvas, Points tool", "Left = include · Right = exclude"),
    3: ("Right sidebar → Segment", "Segment Frame"),
    4: ("Right sidebar → Propagation", "Propagate to End"),
    5: ("Inspect → Shot Profiles", "Ctrl+Shift+P"),
    6: ("Canvas, Brush tool", "B · Shift = erase · [ ] = size"),
    7: ("File → Export", "Ctrl+E"),
    8: ("File → Media Library", "Ctrl+L"),
    9: ("Inspect → Matte QC Inspector", "Ctrl+Shift+M"),
    10: ("Inspect → Shot Profiles", "Ctrl+Shift+P"),
    11: ("Inspect → GPU Performance Monitor", "Ctrl+Shift+G"),
    12: ("Export → Batch Render Queue", "Inspect → History: Ctrl+Shift+H"),
    13: ("Right sidebar → Segment", "Text Segment (SAM 3.1)"),
    14: ("Right sidebar → Segment → Auto-Roto…", "Also Export → Auto-Roto…"),
}


_RAIL_NUMBER_ROLE = int(Qt.ItemDataRole.UserRole) + 1
_RAIL_DONE_ROLE = int(Qt.ItemDataRole.UserRole) + 2

_STYLE = f"""
QDialog#tutorialDialog {{ background-color: #1a1a1e; }}
QFrame#tutorialSidebar {{
    background-color: #18181c;
    border-right: 1px solid {BORDER};
}}
QFrame#tutorialDetail {{ background-color: {BG_DARK}; }}
QLabel#brandTitle {{ color: #e8e8ec; font-size: 13px; font-weight: 600; }}
QLabel#brandSub {{
    color: {TEXT_MUTED}; font-size: 9px; font-weight: 600; letter-spacing: 1px;
}}
QLabel#sidebarKeys {{ color: #4c4c56; font-size: 10px; }}
QListWidget#tutorialRail {{
    background: transparent; border: none; outline: none; padding: 0px;
}}
QListWidget#tutorialRail::item {{ border: none; padding: 0px; }}
QListWidget#tutorialRail::item:hover,
QListWidget#tutorialRail::item:selected {{ background: transparent; }}
QLabel#stepKicker {{
    color: {ACCENT}; font-size: 10px; font-weight: 700; letter-spacing: 1px;
}}
QLabel#stepTitle {{ color: #f0f0f3; font-size: 22px; font-weight: 600; }}
QProgressBar#tutorialProgress {{
    background-color: #2a2a30; border: none; border-radius: 3px;
}}
QProgressBar#tutorialProgress::chunk {{
    background-color: {ACCENT}; border-radius: 3px;
}}
QFrame#whereCard {{
    background-color: #1a222e;
    border: 1px solid #2a3a52;
    border-left: 3px solid {ACCENT};
    border-radius: 8px;
}}
QLabel#whereTag {{
    color: {ACCENT}; font-size: 9px; font-weight: 700; letter-spacing: 1px;
    background: transparent; border: none;
}}
QLabel#shortcutChip {{
    color: #cfe3ff; background-color: #24344a; border: 1px solid #365173;
    border-radius: 4px; padding: 2px 8px; font-size: 10px; font-weight: 600;
}}
QLabel#whereText {{
    color: #dbe8fe; font-size: 13px; background: transparent; border: none;
}}
QLabel#stepBody {{ color: #c3c3cd; font-size: 13px; background: transparent; }}
QLabel#stepHint {{ color: #6b6b76; font-size: 10px; }}
QFrame#footerDivider {{ background-color: {BORDER}; border: none; }}
QPushButton#ghostButton {{
    background-color: transparent; border: 1px solid transparent;
    color: {TEXT_SECONDARY}; padding: 4px 10px;
}}
QPushButton#ghostButton:hover {{
    background-color: #2a2a2f; color: #d4d4d8; border-color: {BORDER_LIGHT};
}}
"""


def _body_html(text: str) -> str:
    """Render a step body as spacious paragraphs, with bullets for '• ' lines."""
    parts: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("• "):
            parts.append(
                '<div style="margin-left: 16px; text-indent: -11px;'
                f' margin-bottom: 6px;">•&nbsp;&nbsp;{html.escape(line[2:])}</div>'
            )
        else:
            parts.append(
                f'<p style="margin: 0 0 10px 0;">{html.escape(line)}</p>'
            )
    return "".join(parts)


class _StepItemDelegate(QStyledItemDelegate):
    """Paints a numbered step row: accent pill when active, tick when done."""

    ROW_HEIGHT = 36
    BADGE = 22

    def paint(self, painter: QPainter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = option.rect.adjusted(2, 2, -2, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        done = bool(index.data(_RAIL_DONE_ROLE))
        number = str(index.data(_RAIL_NUMBER_ROLE) or "")
        title = str(index.data(Qt.ItemDataRole.DisplayRole) or "")

        painter.setPen(Qt.PenStyle.NoPen)
        if selected:
            painter.setBrush(QColor("#23394f"))
            painter.drawRoundedRect(rect, 7, 7)
        elif hovered:
            painter.setBrush(QColor("#232329"))
            painter.drawRoundedRect(rect, 7, 7)

        badge = QRect(
            rect.left() + 10,
            rect.center().y() - self.BADGE // 2,
            self.BADGE,
            self.BADGE,
        )
        badge_bg = None
        badge_fg = QColor(TEXT_MUTED)
        badge_text = number
        if selected:
            badge_bg = QColor("#2f6aa6")
            badge_fg = QColor("#ffffff")
        elif done:
            badge_bg = QColor("#1e2823")
            badge_fg = QColor("#6fa88a")
            badge_text = "✓"
        if badge_bg is not None:
            painter.setBrush(badge_bg)
            painter.drawEllipse(badge)

        badge_font = QFont(option.font)
        badge_font.setPixelSize(10)
        badge_font.setBold(selected)
        painter.setFont(badge_font)
        painter.setPen(badge_fg)
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, badge_text)

        title_rect = QRect(
            badge.right() + 10,
            rect.top(),
            max(0, rect.right() - badge.right() - 16),
            rect.height(),
        )
        title_font = QFont(option.font)
        title_font.setPixelSize(12)
        title_font.setBold(selected)
        painter.setFont(title_font)
        if selected:
            title_color = QColor("#ffffff")
        elif hovered:
            title_color = QColor("#d4d4d8")
        elif done:
            title_color = QColor("#8b8b94")
        else:
            title_color = QColor("#a0a0aa")
        painter.setPen(title_color)
        elided = painter.fontMetrics().elidedText(
            title, Qt.TextElideMode.ElideRight, title_rect.width()
        )
        painter.drawText(
            title_rect,
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            elided,
        )
        painter.restore()


class TutorialDialog(QDialog):
    """Interactive walkthrough with navigation progress and try-it actions."""

    action_requested = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("tutorialDialog")
        self.setWindowTitle("How Better Brush works")
        self.setModal(True)
        self.setMinimumSize(880, 600)
        self.resize(980, 680)
        self.setStyleSheet(_STYLE)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ── Sidebar: brand header, numbered step rail, key hints ──────────
        sidebar = QFrame()
        sidebar.setObjectName("tutorialSidebar")
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(16, 20, 14, 16)
        side.setSpacing(14)

        brand = QHBoxLayout()
        brand.setSpacing(10)
        logo = QLabel()
        pix = logo_pixmap(28)
        if not pix.isNull():
            logo.setPixmap(pix)
        else:
            logo.setText("BB")
            logo.setStyleSheet(
                f"color: {ACCENT}; font-size: 16px; font-weight: 700;"
            )
        brand.addWidget(logo)
        brand_text = QVBoxLayout()
        brand_text.setSpacing(0)
        brand_title = QLabel("Better Brush")
        brand_title.setObjectName("brandTitle")
        brand_text.addWidget(brand_title)
        brand_sub = QLabel("QUICK START GUIDE")
        brand_sub.setObjectName("brandSub")
        brand_text.addWidget(brand_sub)
        brand.addLayout(brand_text)
        brand.addStretch(1)
        side.addLayout(brand)

        # Hovering a rail step previews it; clicking jumps to it.
        self._rail = QListWidget()
        self._rail.setObjectName("tutorialRail")
        self._rail.setFixedWidth(232)
        self._rail.setFrameShape(QFrame.Shape.NoFrame)
        self._rail.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._rail.setMouseTracking(True)
        # Long step names must elide rather than force a horizontal scrollbar.
        self._rail.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._rail.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._rail.setWordWrap(False)
        self._rail.setItemDelegate(_StepItemDelegate(self._rail))
        for index, (title, _body) in enumerate(_STEPS):
            item = QListWidgetItem(title.split(" · ", 1)[-1])
            item.setToolTip(self._step_tooltip(index))
            item.setData(_RAIL_NUMBER_ROLE, f"{index + 1:02d}")
            item.setSizeHint(QSize(220, _StepItemDelegate.ROW_HEIGHT))
            self._rail.addItem(item)
        self._rail.itemEntered.connect(self._on_rail_hovered)
        self._rail.currentRowChanged.connect(self._on_rail_selected)
        side.addWidget(self._rail, stretch=1)

        keys = QLabel("←  →  move      Esc  close")
        keys.setObjectName("sidebarKeys")
        keys.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side.addWidget(keys)
        outer.addWidget(sidebar)

        # ── Detail pane ───────────────────────────────────────────────────
        detail = QFrame()
        detail.setObjectName("tutorialDetail")
        root = QVBoxLayout(detail)
        root.setContentsMargins(32, 26, 32, 22)
        root.setSpacing(0)

        self._count = QLabel("")
        self._count.setObjectName("stepKicker")
        root.addWidget(self._count)
        root.addSpacing(6)

        self._title = QLabel("")
        self._title.setObjectName("stepTitle")
        self._title.setWordWrap(True)
        root.addWidget(self._title)
        root.addSpacing(14)

        self._progress = QProgressBar()
        self._progress.setObjectName("tutorialProgress")
        self._progress.setRange(0, len(_STEPS))
        self._progress.setValue(1)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        root.addWidget(self._progress)
        root.addSpacing(20)

        # Where card: tag + hint chip on top, location text underneath.
        self._where_card = QFrame()
        self._where_card.setObjectName("whereCard")
        card = QVBoxLayout(self._where_card)
        card.setContentsMargins(14, 10, 14, 12)
        card.setSpacing(6)
        card_top = QHBoxLayout()
        card_top.setSpacing(8)
        where_tag = QLabel("WHERE")
        where_tag.setObjectName("whereTag")
        card_top.addWidget(where_tag)
        card_top.addStretch(1)
        self._shortcut = QLabel("")
        self._shortcut.setObjectName("shortcutChip")
        card_top.addWidget(self._shortcut)
        card.addLayout(card_top)
        self._where = QLabel("")
        self._where.setObjectName("whereText")
        self._where.setWordWrap(True)
        self._where.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        card.addWidget(self._where)
        root.addWidget(self._where_card)
        root.addSpacing(18)

        self._body = QLabel("")
        self._body.setObjectName("stepBody")
        self._body.setWordWrap(True)
        self._body.setTextFormat(Qt.TextFormat.RichText)
        self._body.setAlignment(
            Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft
        )
        root.addWidget(self._body)

        root.addStretch(1)
        root.addSpacing(10)

        self._hint = QLabel("")
        self._hint.setObjectName("stepHint")
        self._hint.setWordWrap(True)
        root.addWidget(self._hint)
        root.addSpacing(10)

        divider = QFrame()
        divider.setObjectName("footerDivider")
        divider.setFixedHeight(1)
        root.addWidget(divider)
        root.addSpacing(12)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self._btn_try = QPushButton("Try it now")
        self._btn_try.setProperty("cssClass", "primary")
        self._btn_try.setMinimumHeight(30)
        self._btn_try.setToolTip("Open the related editor action and close this guide")
        self._btn_try.clicked.connect(self._try_it)
        actions.addWidget(self._btn_try)
        actions.addStretch(1)
        self._btn_prev = QPushButton("Back")
        self._btn_prev.setMinimumHeight(30)
        self._btn_prev.setToolTip("Previous step (Left arrow)")
        self._btn_prev.clicked.connect(self._go_prev)
        actions.addWidget(self._btn_prev)
        self._btn_next = QPushButton("Next")
        self._btn_next.setProperty("cssClass", "accent")
        self._btn_next.setMinimumHeight(30)
        self._btn_next.setToolTip("Next step (Right arrow)")
        self._btn_next.clicked.connect(self._go_next)
        actions.addWidget(self._btn_next)
        self._btn_skip = QPushButton("Close")
        self._btn_skip.setObjectName("ghostButton")
        self._btn_skip.setMinimumHeight(30)
        self._btn_skip.setToolTip("Close this guide (Esc)")
        self._btn_skip.clicked.connect(self.reject)
        actions.addWidget(self._btn_skip)
        root.addLayout(actions)

        outer.addWidget(detail, stretch=1)

        self._step = 0
        self._show_step()

    # ── Rail helpers ──────────────────────────────────────────────────────
    def _step_tooltip(self, index: int) -> str:
        """Hover text for a rail entry: the step, where, and the shortcut.

        The body is trimmed to its first line - a tooltip is a preview, and
        dumping the whole step into it produces an unreadable wall of text.
        """
        title, body = _STEPS[index]
        where, shortcut = _STEP_META.get(index, ("", ""))
        first = body.split("\n")[0].strip()
        if len(first) > 110:
            first = first[:107].rstrip() + "…"
        lines = [title, "", first]
        if where:
            lines += ["", f"Where: {where}"]
        if shortcut:
            lines.append(f"Shortcut: {shortcut}")
        return "\n".join(lines)

    def _on_rail_hovered(self, row: int) -> None:
        """Hovering a step previews it without discarding the current one."""
        if row < 0 or row == self._step:
            return
        title, _body = _STEPS[row]
        where, shortcut = _STEP_META.get(row, ("", ""))
        preview = f"{title}"
        if where:
            preview += f"\n{where}"
        if shortcut:
            preview += f"  ({shortcut})"
        self._hint.setText(f"Hover preview → {preview}")

    def _on_rail_selected(self, row: int) -> None:
        if row >= 0 and row != self._step:
            self._step = row
            self._show_step()

    # ── Navigation ────────────────────────────────────────────────────────
    def _show_step(self) -> None:
        title, body = _STEPS[self._step]
        self._count.setText(f"STEP {self._step + 1:02d} OF {len(_STEPS)}")
        self._title.setText(title.split(" · ", 1)[-1])
        self._title.setAccessibleName(title)
        self._body.setText(_body_html(body))
        where, shortcut = _STEP_META.get(self._step, ("", ""))
        self._where_card.setVisible(bool(where))
        if where:
            self._where.setText(where)
            self._where.setToolTip(where)
            self._shortcut.setText(shortcut)
            self._shortcut.setVisible(bool(shortcut))
            self._shortcut.setToolTip(shortcut)
        self._progress.setValue(self._step + 1)
        for row in range(self._rail.count()):
            self._rail.item(row).setData(_RAIL_DONE_ROLE, row < self._step)
        self._rail.viewport().update()
        # Keep the rail in step without re-entering _on_rail_selected.
        if self._rail.currentRow() != self._step:
            self._rail.blockSignals(True)
            self._rail.setCurrentRow(self._step)
            self._rail.blockSignals(False)
        action = _STEP_ACTIONS.get(self._step)
        if action is None:
            self._btn_try.setVisible(False)
            self._hint.setText("Use Next to continue through the workflow.")
        else:
            self._btn_try.setVisible(True)
            self._btn_try.setText(action[1])
            self._hint.setText(
                "Try the action now, or continue with Next."
                "  ·  Hover a step on the left to preview it."
            )
        self._btn_prev.setEnabled(self._step > 0)
        last = self._step == len(_STEPS) - 1
        self._btn_next.setText("Finish" if last else "Next")
        self._btn_skip.setVisible(not last)

    def _try_it(self) -> None:
        action = _STEP_ACTIONS.get(self._step)
        if action is not None:
            self.action_requested.emit(action[0])
        self.accept()

    def _go_prev(self) -> None:
        if self._step > 0:
            self._step -= 1
            self._show_step()

    def _go_next(self) -> None:
        if self._step < len(_STEPS) - 1:
            self._step += 1
            self._show_step()
        else:
            self.accept()

    def keyPressEvent(self, event) -> None:
        """Arrow keys walk the guide; Esc closes it."""
        key = event.key()
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Backspace):
            self._go_prev()
        elif key == Qt.Key.Key_Right:
            self._go_next()
        else:
            super().keyPressEvent(event)
