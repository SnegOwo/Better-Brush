"""Dialog asking whether Auto-Roto should find one named subject or all."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class AutoRotoDialog(QDialog):
    """Auto-Roto prompt: blank finds every subject, text finds one subject."""

    def __init__(
        self,
        parent: QWidget | None = None,
        initial_text: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Auto-Roto")
        self.setModal(True)
        self.setMinimumWidth(430)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 14)
        root.setSpacing(10)

        title = QLabel("Auto-Roto")
        title.setStyleSheet("font-size: 16px; font-weight: 600; color: #d4d4d8;")
        root.addWidget(title)

        intro = QLabel(
            "Leave the subject blank to find every subject in each shot with "
            "the current model. Type a subject name to find only that "
            "subject with SAM 3.1 text prompts."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #9a9aa4; font-size: 11px;")
        root.addWidget(intro)

        self._edit = QLineEdit(initial_text)
        self._edit.setPlaceholderText("Subject (optional): e.g. the guitarist")
        root.addWidget(self._edit)

        hint = QLabel(
            "Every subject found is tracked through its shot and added as "
            "its own object."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #9a9aa4; font-size: 11px;")
        root.addWidget(hint)

        actions = QHBoxLayout()
        actions.addStretch()
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        actions.addWidget(cancel)
        ok = QPushButton("Auto-Roto")
        ok.setProperty("cssClass", "accent")
        ok.clicked.connect(self.accept)
        actions.addWidget(ok)
        root.addLayout(actions)

    def text(self) -> str | None:
        """Return the stripped subject, or ``None`` when blank (find all)."""
        value = self._edit.text().strip()
        return value or None


__all__ = ["AutoRotoDialog"]
