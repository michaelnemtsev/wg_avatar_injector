"""WG Avatar Injector: a small desktop tool for re-skinning VSeeFace avatars.

Open a .vsfavatar, see every 2D texture it contains, copy any of them out,
bring edited versions back in, check the result on the 3D model and save the
avatar under a new name.

Run with:  python avatar_injector.py [path-to-avatar.vsfavatar]
"""

from __future__ import annotations

import os
import sys
import traceback
from typing import Dict, List, Optional

from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from gl_render import PreviewWidget, pil_to_qimage, portrait_camera, qimage_to_pil, render_offscreen
from vsf_bundle import IMAGE_EXTENSIONS, AvatarBundle, TexKey, TextureEntry
from vsf_scene import KNOWN_SHADER_PREFIXES, RULE_SHADERS, Scene, build_scene

APP_NAME = "WG Avatar Injector"
CARD_IMAGE = 208
ACCENT = "#4c9aff"
MODIFIED = "#f0a030"
REMOVED = "#e8695f"

STYLE = f"""
QWidget {{ font-size: 10pt; }}
QScrollArea, #gridHost {{ background: #1e2025; border: none; }}
#card {{ background: #2a2d34; border: 2px solid #2a2d34; border-radius: 8px; }}
#card[selected="true"] {{ border-color: {ACCENT}; }}
#card[modified="true"] {{ background: #33302a; }}
#cardName {{ font-weight: 600; }}
#cardInfo, #cardRole, #hint {{ color: #9aa0ab; font-size: 9pt; }}
#cardState {{ color: {MODIFIED}; font-size: 9pt; }}
#sectionTitle {{ color: #c8ccd4; font-size: 11pt; font-weight: 600; padding: 10px 4px 2px 4px; }}
#pathLabel {{ color: #c8ccd4; }}
QPushButton, QToolButton {{ padding: 4px 9px; }}
QPushButton#expression {{ padding: 3px 10px; border: 1px solid #454a56; border-radius: 11px; background: #2a2d34; }}
QPushButton#expression[custom="true"] {{ border-color: #6b7384; font-weight: 600; }}
QPushButton#expression:checked {{ background: {ACCENT}; border-color: {ACCENT}; color: #0b1220; }}
#expressionScroll, #expressionScroll > QWidget > QWidget {{ background: transparent; }}
QPushButton#primary {{ background: {ACCENT}; color: #0b1220; font-weight: 600; padding: 6px 18px; border-radius: 4px; }}
QPushButton#primary:disabled {{ background: #3a3f4a; color: #7d838f; }}
"""


def is_image_file(path: str) -> bool:
    return path.lower().endswith(IMAGE_EXTENSIONS)


def card_pixmap(image: Optional[Image.Image], size: int, ratio: float, badge: str = "",
                error: str = "", badge_colour: str = "") -> QtGui.QPixmap:
    """Texture preview on a checkerboard, so transparency is visible."""
    pixels = int(size * ratio)
    pixmap = QtGui.QPixmap(pixels, pixels)
    pixmap.setDevicePixelRatio(ratio)
    painter = QtGui.QPainter(pixmap)
    painter.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)
    cell = 13
    for row in range(size // cell + 1):
        for col in range(size // cell + 1):
            shade = 58 if (row + col) % 2 else 74
            painter.fillRect(col * cell, row * cell, cell, cell, QtGui.QColor(shade, shade, shade + 4))
    if image is not None:
        qimage = pil_to_qimage(image)
        scale = min(size / qimage.width(), size / qimage.height())
        width, height = qimage.width() * scale, qimage.height() * scale
        target = QtCore.QRectF((size - width) / 2, (size - height) / 2, width, height)
        painter.drawImage(target, qimage)
    else:
        painter.setPen(QtGui.QColor(220, 150, 150))
        painter.drawText(QtCore.QRect(8, 8, size - 16, size - 16),
                         QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, error or "No preview")
    if badge:
        font = painter.font()
        font.setPointSizeF(8.0)
        font.setBold(True)
        painter.setFont(font)
        metrics = QtGui.QFontMetrics(font)
        rect = QtCore.QRectF(6, 6, metrics.horizontalAdvance(badge) + 14, metrics.height() + 6)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(QtGui.QColor(badge_colour or MODIFIED))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QtGui.QColor(30, 22, 8))
        painter.drawText(rect, QtCore.Qt.AlignCenter, badge)
    painter.end()
    return pixmap


class FlowLayout(QtWidgets.QLayout):
    """Left-to-right layout that wraps, so the texture grid adapts to the window width."""

    def __init__(self, parent=None, spacing: int = 10):
        super().__init__(parent)
        self._items: List[QtWidgets.QLayoutItem] = []
        self._spacing = spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, index):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):
        return QtCore.Qt.Orientations(QtCore.Qt.Orientation(0))

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QtCore.QRect(0, 0, width, 0), dry_run=True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, dry_run=False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QtCore.QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _arrange(self, rect, dry_run: bool) -> int:
        x, y, row_height = rect.x(), rect.y(), 0
        for item in self._items:
            hint = item.sizeHint()
            if x + hint.width() > rect.right() + 1 and row_height > 0:
                x = rect.x()
                y += row_height + self._spacing
                row_height = 0
            if not dry_run:
                item.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x += hint.width() + self._spacing
            row_height = max(row_height, hint.height())
        return y + row_height - rect.y()


class ElidedLabel(QtWidgets.QLabel):
    """Single-line label that shortens long text with an ellipsis."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(parent)
        self._full = ""
        self.setFull(text)

    def setFull(self, text: str) -> None:
        self._full = text
        self._apply()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply()

    def _apply(self) -> None:
        metrics = QtGui.QFontMetrics(self.font())
        super().setText(metrics.elidedText(self._full, QtCore.Qt.ElideRight, max(self.width() - 2, 20)))

    def minimumSizeHint(self):
        return QtCore.QSize(20, super().minimumSizeHint().height())


class TextureCard(QtWidgets.QFrame):
    def __init__(self, entry: TextureEntry, window: "MainWindow"):
        super().__init__()
        self.entry = entry
        self.window = window
        self.setObjectName("card")
        self.setAcceptDrops(True)
        self.setFixedWidth(CARD_IMAGE + 24)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(4)

        self.image = QtWidgets.QLabel()
        self.image.setFixedSize(CARD_IMAGE, CARD_IMAGE)
        self.image.setCursor(QtCore.Qt.PointingHandCursor)
        layout.addWidget(self.image)

        self.name = ElidedLabel()
        self.name.setObjectName("cardName")
        self.info = ElidedLabel()
        self.info.setObjectName("cardInfo")
        self.role = ElidedLabel()
        self.role.setObjectName("cardRole")
        self.state = ElidedLabel()
        self.state.setObjectName("cardState")
        for label in (self.name, self.info, self.role, self.state):
            layout.addWidget(label)

        buttons = QtWidgets.QHBoxLayout()
        buttons.setSpacing(4)
        self.paste_button = QtWidgets.QPushButton("Paste")
        self.paste_button.setToolTip("Replace this texture with the image on the clipboard")
        self.paste_button.clicked.connect(lambda: window.paste_texture(entry))
        self.import_button = QtWidgets.QPushButton("Import…")
        self.import_button.setToolTip("Replace this texture with an image file. You can also drop a file on the card.")
        self.import_button.clicked.connect(lambda: window.import_texture(entry))
        self.more_button = QtWidgets.QToolButton()
        self.more_button.setText("More")
        self.more_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.more_button.setMenu(self._build_menu())
        for button in (self.paste_button, self.import_button, self.more_button):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.refresh()

    def _build_menu(self) -> QtWidgets.QMenu:
        window, entry = self.window, self.entry
        menu = QtWidgets.QMenu(self)
        menu.setToolTipsVisible(True)
        menu.addAction("Copy image", lambda: window.copy_texture(entry))
        menu.addAction("Paste from clipboard", lambda: window.paste_texture(entry))
        menu.addAction("Import file…", lambda: window.import_texture(entry))
        menu.addSeparator()
        menu.addAction("Export as PNG…", lambda: window.export_texture(entry))
        menu.addAction("Edit in external app", lambda: window.edit_external(entry))
        if entry.is_thumbnail:
            menu.addSeparator()
            menu.addAction("Render from 3D model (portrait)", lambda: window.render_thumbnail(from_view=False))
            menu.addAction("Render from current 3D view", lambda: window.render_thumbnail(from_view=True))
        menu.addSeparator()
        menu.addAction("Make blank (transparent black)", lambda: window.blank_texture(entry, white=False))
        menu.addAction("Make blank (white)", lambda: window.blank_texture(entry, white=True))
        self.remove_action = menu.addAction("Remove from file", lambda: window.remove_texture(entry))
        self.remove_action.setToolTip("Delete this texture from the saved avatar and leave the slots that used it empty")
        menu.addSeparator()
        self.revert_action = menu.addAction("Revert to original", lambda: window.revert_texture(entry))
        return menu

    def refresh(self) -> None:
        entry = self.entry
        preview = self.window.bundle.current_preview(entry) if self.window.bundle else None
        ratio = self.devicePixelRatioF()
        badge = "REMOVED" if entry.removed else ("REPLACED" if entry.modified else "")
        self.image.setPixmap(card_pixmap(preview, CARD_IMAGE, ratio, badge, entry.decode_error,
                                         REMOVED if entry.removed else MODIFIED))
        self.name.setFull(entry.name)
        if entry.modified and entry.override is not None and entry.override.size != (entry.width, entry.height):
            size = f"{entry.override.width}×{entry.override.height} (was {entry.width}×{entry.height})"
            self.info.setFull(f"{size} · {entry.format_name}")
        else:
            self.info.setFull(entry.info_line)
        self.role.setFull(entry.role_summary)
        if entry.removed:
            self.state.setFull("Will be removed when you save")
        else:
            self.state.setFull(f"Replaced with: {entry.override_label}" if entry.modified else "")
        self.state.setVisible(True)
        self.revert_action.setEnabled(entry.modified)
        self.remove_action.setEnabled(not entry.removed)
        tooltip = entry.usage_details() + "\n\nClick the image to copy it to the clipboard."
        self.image.setToolTip(tooltip)
        self.name.setToolTip(tooltip)
        self.role.setToolTip(tooltip)
        self.setProperty("modified", "true" if entry.modified else "false")
        self._restyle()

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self._restyle()

    def _restyle(self) -> None:
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event) -> None:
        if event.button() == QtCore.Qt.LeftButton:
            self.window.select(self.entry)
            if self.image.geometry().contains(event.pos()):
                self.window.copy_texture(self.entry)
        super().mousePressEvent(event)

    def contextMenuEvent(self, event) -> None:
        self.window.select(self.entry)
        self.more_button.menu().exec_(event.globalPos())

    def dragEnterEvent(self, event) -> None:
        mime = event.mimeData()
        if mime.hasImage() or any(is_image_file(u.toLocalFile()) for u in mime.urls()):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        mime = event.mimeData()
        files = [u.toLocalFile() for u in mime.urls() if is_image_file(u.toLocalFile())]
        if files:
            self.window.apply_file(self.entry, files[0])
        elif mime.hasImage():
            self.window.apply_qimage(self.entry, QtGui.QImage(mime.imageData()), "dropped image")
        event.acceptProposedAction()


class SaveWorker(QtCore.QThread):
    progress = QtCore.pyqtSignal(str)
    succeeded = QtCore.pyqtSignal(str)
    failed = QtCore.pyqtSignal(str)

    def __init__(self, bundle: AvatarBundle, out_path: str, compress: bool):
        super().__init__()
        self.bundle, self.out_path, self.compress = bundle, out_path, compress

    def run(self) -> None:
        try:
            self.succeeded.emit(self.bundle.save_as(self.out_path, self.compress, self.progress.emit))
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1500, 920)
        self.setAcceptDrops(True)
        self.settings = QtCore.QSettings("WGAvatarInjector", "AvatarInjector")

        self.bundle: Optional[AvatarBundle] = None
        self.scene: Optional[Scene] = None
        self.cards: Dict[TexKey, TextureCard] = {}
        self.selected: Optional[TexKey] = None
        self.dirty = False
        self.worker: Optional[SaveWorker] = None

        self.watcher = QtCore.QFileSystemWatcher(self)
        self.watcher.fileChanged.connect(self._watched_file_changed)
        self.watched: Dict[str, TexKey] = {}
        self.watch_signatures: Dict[str, tuple] = {}
        self._pending_reloads: set = set()

        self._build_ui()
        self._populate_expressions()
        self._update_state()

    # ------------------------------------------------------------------- UI

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(10, 10, 10, 6)
        root.setSpacing(8)

        top = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton("Open avatar…")
        self.open_button.clicked.connect(lambda: self.open_avatar())
        self.path_label = ElidedLabel("No avatar loaded. Open a .vsfavatar file or drop one on this window.")
        self.path_label.setObjectName("pathLabel")
        self.report_button = QtWidgets.QPushButton("Texture report")
        self.report_button.setToolTip("List every texture, every material slot and anything left unreferenced")
        self.report_button.clicked.connect(self.show_report)
        self.export_all_button = QtWidgets.QPushButton("Export all…")
        self.export_all_button.setToolTip("Write every texture to a folder as PNG. Edits saved to those files are picked up automatically.")
        self.export_all_button.clicked.connect(self.export_all)
        self.import_folder_button = QtWidgets.QPushButton("Import folder…")
        self.import_folder_button.setToolTip("Replace textures with the images in a folder, matched by file name")
        self.import_folder_button.clicked.connect(self.import_folder)
        top.addWidget(self.open_button)
        top.addWidget(self.path_label, 1)
        top.addWidget(self.report_button)
        top.addWidget(self.export_all_button)
        top.addWidget(self.import_folder_button)
        root.addLayout(top)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        root.addWidget(splitter, 1)

        # Texture grid.
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.grid_host = QtWidgets.QWidget()
        self.grid_host.setObjectName("gridHost")
        self.grid_layout = QtWidgets.QVBoxLayout(self.grid_host)
        self.grid_layout.setContentsMargins(10, 4, 10, 10)
        self.grid_layout.setSpacing(4)
        self.grid_layout.addStretch(1)
        self.scroll.setWidget(self.grid_host)
        splitter.addWidget(self.scroll)

        # 3D preview.
        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        side_layout.setContentsMargins(8, 0, 0, 0)
        title = QtWidgets.QLabel("3D preview")
        title.setObjectName("sectionTitle")
        hint = QtWidgets.QLabel("Drag to rotate, right-drag to pan, scroll to zoom. Replaced textures show up here straight away.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        self.preview = PreviewWidget()
        view_row = QtWidgets.QHBoxLayout()
        self.fit_button = QtWidgets.QPushButton("Whole model")
        self.fit_button.clicked.connect(self.preview.view_fit)
        self.portrait_button = QtWidgets.QPushButton("Portrait")
        self.portrait_button.setToolTip("Head-and-shoulders framing, as used for the automatic thumbnail")
        self.portrait_button.clicked.connect(self.preview.view_portrait)
        self.thumb_view_button = QtWidgets.QPushButton("Use this view as thumbnail")
        self.thumb_view_button.setToolTip("Render the current view and use it as the avatar's thumbnail")
        self.thumb_view_button.clicked.connect(lambda: self.render_thumbnail(from_view=True))
        view_row.addWidget(self.fit_button)
        view_row.addWidget(self.portrait_button)
        view_row.addStretch(1)
        view_row.addWidget(self.thumb_view_button)
        self.auto_thumb = QtWidgets.QCheckBox("Re-render the thumbnail from the 3D model when saving")
        self.auto_thumb.setToolTip(
            "When skin textures were replaced, the thumbnail stored in the file is rendered again so it shows the new look.\n"
            "A thumbnail you import, paste or set from a view yourself is always kept.")
        self.auto_thumb.setChecked(self.settings.value("auto_thumb", "true") == "true")
        self.expression_title = QtWidgets.QLabel("Expressions")
        self.expression_title.setObjectName("sectionTitle")
        self.expression_hint = QtWidgets.QLabel("")
        self.expression_hint.setObjectName("hint")
        self.expression_hint.setWordWrap(True)
        self.expression_reset = QtWidgets.QPushButton("Reset")
        self.expression_reset.setToolTip("Switch every expression off")
        self.expression_reset.clicked.connect(self.reset_expressions)
        expression_head = QtWidgets.QHBoxLayout()
        expression_head.addWidget(self.expression_title)
        expression_head.addStretch(1)
        expression_head.addWidget(self.expression_reset)
        self.expression_host = QtWidgets.QWidget()
        self.expression_flow = FlowLayout(self.expression_host, spacing=5)
        self.expression_scroll = QtWidgets.QScrollArea()
        self.expression_scroll.setObjectName("expressionScroll")
        self.expression_scroll.setWidgetResizable(True)
        self.expression_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.expression_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.expression_scroll.setMaximumHeight(112)
        self.expression_scroll.setWidget(self.expression_host)
        self.expression_buttons: Dict[str, QtWidgets.QPushButton] = {}

        side_layout.addWidget(title)
        side_layout.addWidget(hint)
        side_layout.addWidget(self.preview, 1)
        side_layout.addLayout(view_row)
        side_layout.addLayout(expression_head)
        side_layout.addWidget(self.expression_scroll)
        side_layout.addWidget(self.expression_hint)
        side_layout.addWidget(self.auto_thumb)
        splitter.addWidget(side)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([900, 600])

        bottom = QtWidgets.QHBoxLayout()
        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setObjectName("hint")
        self.keep_size = QtWidgets.QCheckBox("Keep original texture sizes")
        self.keep_size.setToolTip("Resize imported images to the size of the texture they replace (recommended).\n"
                                  "Untick to keep the resolution of the image you import.")
        self.keep_size.setChecked(self.settings.value("keep_size", "true") == "true")
        self.compress = QtWidgets.QCheckBox("Compress saved file (LZ4)")
        self.compress.setToolTip("Produces a much smaller file. Leave unticked for the uncompressed format the\n"
                                 "earlier script wrote, which is known to load in VSeeFace.")
        self.compress.setChecked(self.settings.value("compress", "false") == "true")
        self.save_button = QtWidgets.QPushButton("Save as…")
        self.save_button.setObjectName("primary")
        self.save_button.clicked.connect(self.save_as)
        bottom.addWidget(self.summary_label, 1)
        bottom.addWidget(self.keep_size)
        bottom.addWidget(self.compress)
        bottom.addWidget(self.save_button)
        root.addLayout(bottom)

        self.statusBar().showMessage("Ready.")

        for sequence, handler in (
            (QtGui.QKeySequence.Open, lambda: self.open_avatar()),
            (QtGui.QKeySequence.Save, self.save_as),
            (QtGui.QKeySequence.Paste, self._paste_selected),
            (QtGui.QKeySequence.Copy, self._copy_selected),
        ):
            QtWidgets.QShortcut(sequence, self, activated=handler)

    def _update_state(self) -> None:
        loaded = self.bundle is not None
        busy = self.worker is not None
        for widget in (self.report_button, self.export_all_button, self.import_folder_button, self.save_button):
            widget.setEnabled(loaded and not busy)
        self.open_button.setEnabled(not busy)
        has_scene = loaded and self.scene is not None
        has_thumb = loaded and self.bundle.thumbnail_entry is not None
        self.fit_button.setEnabled(has_scene)
        self.portrait_button.setEnabled(has_scene)
        self.thumb_view_button.setEnabled(has_scene and has_thumb and not busy)
        self.auto_thumb.setEnabled(has_scene and has_thumb)
        if loaded:
            changed = len(self.bundle.modified_entries)
            text = self.bundle.summary()
            if changed:
                removed = sum(1 for e in self.bundle.modified_entries if e.removed)
                parts = []
                if changed > removed:
                    parts.append(f"{changed - removed} replaced")
                if removed:
                    parts.append(f"{removed} to remove")
                text += "   |   " + ", ".join(parts)
            self.summary_label.setText(text)
        else:
            self.summary_label.setText("")

    def notify(self, message: str, timeout: int = 6000) -> None:
        self.statusBar().showMessage(message, timeout)

    def fail(self, title: str, error) -> None:
        QtWidgets.QMessageBox.warning(self, title, str(error))

    # ------------------------------------------------------------ open/load

    def _confirm_discard(self) -> bool:
        if not self.dirty or self.bundle is None or not self.bundle.modified_entries:
            return True
        answer = QtWidgets.QMessageBox.question(
            self, APP_NAME, "You have texture changes that are not saved yet. Discard them?",
            QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
        return answer == QtWidgets.QMessageBox.Discard

    def open_avatar(self, path: Optional[str] = None) -> None:
        if self.worker is not None or not self._confirm_discard():
            return
        if not path:
            start = self.settings.value("last_dir", "")
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open VSeeFace avatar", start, "VSeeFace avatars (*.vsfavatar);;All files (*)")
            if not path:
                return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.notify("Loading avatar…", 0)
            QtWidgets.QApplication.processEvents()
            bundle = AvatarBundle(path)
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            traceback.print_exc()
            self.fail("Could not open the avatar", f"{os.path.basename(path)} could not be read.\n\n{exc}")
            self.notify("Ready.")
            return

        self.settings.setValue("last_dir", os.path.dirname(os.path.abspath(path)))
        self._stop_watching()
        self.bundle, self.scene, self.selected, self.dirty = bundle, None, None, False
        self.path_label.setFull(bundle.path)
        self.setWindowTitle(f"{os.path.basename(bundle.path)} - {APP_NAME}")
        self.preview.set_scene(None, "Building the 3D preview…")
        self._populate_grid()

        try:
            self.notify("Building the 3D preview…", 0)
            QtWidgets.QApplication.processEvents()
            self.scene = build_scene(bundle)
            self.preview.set_scene(self.scene)
            for key in self.scene.texture_keys():
                self._push_preview_texture(key)
        except Exception as exc:
            traceback.print_exc()
            self.scene = None
            self.preview.set_scene(None, f"The 3D preview is not available for this avatar.\n{exc}")
        QtWidgets.QApplication.restoreOverrideCursor()
        self._populate_expressions()
        self._update_state()
        message = f"Loaded {os.path.basename(bundle.path)}: {bundle.summary()}."
        if self.scene is not None and self.scene.warnings:
            message += f" ({len(self.scene.warnings)} mesh warning(s), see the texture report.)"
        self.notify(message, 10000)

    def _populate_grid(self) -> None:
        while self.grid_layout.count():
            item = self.grid_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.cards = {}
        sections = (
            ("skin", "Skin textures (used by the model's materials)"),
            ("thumbnail", "Avatar thumbnail"),
            ("other", "Other textures (not referenced by a material)"),
        )
        for category, title in sections:
            entries = [e for e in self.bundle.textures if e.category == category]
            if not entries:
                continue
            label = QtWidgets.QLabel(f"{title}  ·  {len(entries)}")
            label.setObjectName("sectionTitle")
            self.grid_layout.addWidget(label)
            container = QtWidgets.QWidget()
            flow = FlowLayout(container)
            for entry in entries:
                self.notify(f"Decoding {entry.name}…", 0)
                QtWidgets.QApplication.processEvents()
                self.bundle.load_preview(entry)
                card = TextureCard(entry, self)
                self.cards[entry.key] = card
                flow.addWidget(card)
            self.grid_layout.addWidget(container)
        if self.bundle.other_texture_objects:
            note = QtWidgets.QLabel("Also in the file, listed only: " + ", ".join(self.bundle.other_texture_objects))
            note.setObjectName("hint")
            note.setWordWrap(True)
            self.grid_layout.addWidget(note)
        self.grid_layout.addStretch(1)

    # ---------------------------------------------------------- expressions

    def _populate_expressions(self) -> None:
        while self.expression_flow.count():
            item = self.expression_flow.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.expression_buttons = {}
        expressions = self.scene.expressions if self.scene is not None else []
        shown = [e for e in expressions if e.previewable]
        hidden = [e.name for e in expressions if not e.previewable]
        for expression in shown:
            button = QtWidgets.QPushButton(expression.name)
            button.setObjectName("expression")
            button.setCheckable(True)
            kind = "Custom expression (usually on a hotkey)" if expression.custom else "Standard VRM expression"
            button.setToolTip(f"{kind}\n{expression.description}")
            button.setProperty("custom", "true" if expression.custom else "false")
            button.toggled.connect(self._expressions_toggled)
            self.expression_flow.addWidget(button)
            self.expression_buttons[expression.name] = button
        visible = bool(shown)
        for widget in (self.expression_title, self.expression_reset, self.expression_scroll):
            widget.setVisible(visible)
        notes = []
        if visible:
            notes.append("Toggles change the preview and any thumbnail rendered from it. "
                         "The saved avatar keeps its expressions and hotkeys as they are.")
        if hidden:
            notes.append("Not previewable: " + ", ".join(hidden) + ".")
        self.expression_hint.setText(" ".join(notes))
        self.expression_hint.setVisible(bool(notes))
        self.expression_host.updateGeometry()

    def _expressions_toggled(self) -> None:
        if self.scene is None:
            return
        active = [name for name, button in self.expression_buttons.items() if button.isChecked()]
        try:
            changed = self.scene.set_expressions(active)
        except Exception as exc:
            traceback.print_exc()
            self.notify(f"That expression could not be applied: {exc}")
            return
        self.preview.refresh_batches(changed)
        self.preview.update()
        self.notify("Expressions on: " + ", ".join(active) if active else "All expressions off.")

    def reset_expressions(self) -> None:
        for button in self.expression_buttons.values():
            button.blockSignals(True)
            button.setChecked(False)
            button.blockSignals(False)
        self._expressions_toggled()

    def _push_preview_texture(self, key: TexKey) -> None:
        entry = self.bundle.entry(key) if self.bundle else None
        if entry is None:
            return
        try:
            self.preview.set_texture(key, self.bundle.render_image(entry))
        except Exception:
            self.preview.set_texture(key, None)

    # -------------------------------------------------------------- actions

    def select(self, entry: TextureEntry) -> None:
        self.selected = entry.key
        for key, card in self.cards.items():
            card.set_selected(key == entry.key)

    def _selected_entry(self) -> Optional[TextureEntry]:
        return self.bundle.entry(self.selected) if self.bundle and self.selected else None

    def _copy_selected(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            self.copy_texture(entry)

    def _paste_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            self.notify("Click a texture first, then paste.")
            return
        self.paste_texture(entry)

    def _changed(self, entry: TextureEntry, message: str, timeout: int = 6000) -> None:
        self.dirty = True
        card = self.cards.get(entry.key)
        if card is not None:
            card.refresh()
        if self.scene is not None:
            if entry.key in self.scene.texture_keys():
                self._push_preview_texture(entry.key)
            # Some shaders show or hide geometry depending on a texture (hats, hair under a hat).
            try:
                self.preview.refresh_batches(self.scene.texture_changed(entry.key))
            except Exception:
                traceback.print_exc()
        self._update_state()
        self.notify(message, timeout)

    def copy_texture(self, entry: TextureEntry) -> None:
        try:
            image = self.bundle.current_image(entry)
        except Exception as exc:
            self.fail("Could not copy", f"'{entry.name}' could not be decoded.\n\n{exc}")
            return
        clipboard = QtWidgets.QApplication.clipboard()
        clipboard.setImage(pil_to_qimage(image))
        if not clipboard.mimeData().hasImage():
            self.notify("Windows did not accept the image on the clipboard. Try again, or use More > Export as PNG.")
            return
        self.notify(f"Copied '{entry.name}' ({image.width}×{image.height}) to the clipboard. "
                    "Paste it into your editor, then use Paste or Ctrl+V here to bring the result back.")

    def apply_qimage(self, entry: TextureEntry, qimage: QtGui.QImage, label: str) -> None:
        if qimage.isNull():
            self.notify("The clipboard does not hold an image.")
            return
        self.bundle.set_override(entry, qimage_to_pil(qimage), label, "clipboard", self.keep_size.isChecked())
        self._changed(entry, f"Replaced '{entry.name}' with the {label}.")

    def apply_file(self, entry: TextureEntry, path: str, quiet: bool = False) -> bool:
        try:
            self.bundle.set_override_from_file(entry, path, self.keep_size.isChecked())
        except Exception as exc:
            if not quiet:
                self.fail("Could not import", f"{os.path.basename(path)} could not be read as an image.\n\n{exc}")
            return False
        self._changed(entry, f"Replaced '{entry.name}' with {os.path.basename(path)}.")
        return True

    def paste_texture(self, entry: TextureEntry) -> None:
        mime = QtWidgets.QApplication.clipboard().mimeData()
        if mime.hasImage():
            self.apply_qimage(entry, QtWidgets.QApplication.clipboard().image(), "clipboard image")
            return
        files = [u.toLocalFile() for u in mime.urls() if is_image_file(u.toLocalFile())]
        if files:
            self.apply_file(entry, files[0])
        else:
            self.notify("The clipboard does not hold an image. Copy one in your editor first.")

    def import_texture(self, entry: TextureEntry) -> None:
        patterns = " ".join(f"*{ext}" for ext in IMAGE_EXTENSIONS)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, f"Replace '{entry.name}'", self.settings.value("image_dir", os.path.dirname(self.bundle.path)),
            f"Images ({patterns});;All files (*)")
        if path:
            self.settings.setValue("image_dir", os.path.dirname(path))
            self.apply_file(entry, path)

    def blank_texture(self, entry: TextureEntry, white: bool) -> None:
        self.bundle.set_blank(entry, white)
        self._changed(entry, f"'{entry.name}' will be saved as a blank texture.")

    def remove_texture(self, entry: TextureEntry) -> None:
        self.bundle.set_removed(entry)
        slots = sum(1 for usage in entry.usages if usage.kind == "material")
        where = f"{slots} material slot(s) that use it" if slots else "anything that points at it"
        message = f"'{entry.name}' will be removed from the saved file and {where} left empty."
        if any(usage.kind == "material" and "emissi" in usage.slot.lower() for usage in entry.usages):
            message += " Note: on most shaders an empty emission slot makes the whole material glow."
        self._changed(entry, message + " Use More > Revert to original to undo.", timeout=15000)

    def revert_texture(self, entry: TextureEntry) -> None:
        self.bundle.clear_override(entry)
        self._changed(entry, f"'{entry.name}' is back to the original.")

    # -------------------------------------------------- export / watch files

    def _work_dir(self) -> str:
        stem = os.path.splitext(os.path.basename(self.bundle.path))[0]
        return os.path.join(os.path.dirname(self.bundle.path), f"{stem}_textures")

    def _write_png(self, entry: TextureEntry, path: str) -> None:
        self.bundle.current_image(entry).save(path)
        self._watch(path, entry.key)

    def export_texture(self, entry: TextureEntry) -> None:
        default = os.path.join(self.settings.value("image_dir", os.path.dirname(self.bundle.path)),
                               self.bundle.export_names()[entry.key])
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, f"Export '{entry.name}'", default, "PNG image (*.png)")
        if not path:
            return
        try:
            self._write_png(entry, path)
        except Exception as exc:
            self.fail("Could not export", exc)
            return
        self.settings.setValue("image_dir", os.path.dirname(path))
        self.notify(f"Exported to {path}. Saving over that file re-imports it automatically.")

    def edit_external(self, entry: TextureEntry) -> None:
        try:
            folder = self._work_dir()
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, self.bundle.export_names()[entry.key])
            self._write_png(entry, path)
            os.startfile(path)  # opens with the default app for PNG files
        except Exception as exc:
            self.fail("Could not open the editor", exc)
            return
        self.notify(f"Opened {path}. Save in your editor and the texture updates here.", 10000)

    def export_all(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Export all textures to a folder", os.path.dirname(self._work_dir()))
        if not folder:
            return
        if os.path.normcase(os.path.abspath(folder)) == os.path.normcase(os.path.dirname(self.bundle.path)):
            folder = self._work_dir()  # keep exported PNGs out of the avatar folder itself
        names = self.bundle.export_names()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        written, errors = 0, []
        try:
            os.makedirs(folder, exist_ok=True)
            for entry in self.bundle.textures:
                try:
                    self._write_png(entry, os.path.join(folder, names[entry.key]))
                    written += 1
                except Exception as exc:
                    errors.append(f"{entry.name}: {exc}")
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if errors:
            self.fail("Some textures were not exported", "\n".join(errors))
        self.notify(f"Exported {written} texture(s) to {folder}. Edits saved to those files are picked up automatically.", 12000)

    def import_folder(self) -> None:
        start = self._work_dir() if os.path.isdir(self._work_dir()) else os.path.dirname(self.bundle.path)
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Import textures from a folder", start)
        if not folder:
            return
        files = [os.path.join(folder, name) for name in sorted(os.listdir(folder)) if is_image_file(name)]
        self._import_matching(files, f"in {os.path.basename(folder)}")

    def _import_matching(self, files: List[str], where: str) -> None:
        matched, unmatched = 0, []
        for path in files:
            entry = self.bundle.match_by_file_name(path)
            if entry is not None and self.apply_file(entry, path, quiet=True):
                matched += 1
            else:
                unmatched.append(os.path.basename(path))
        message = f"Replaced {matched} texture(s) from {len(files)} image file(s) {where}."
        if unmatched:
            shown = ", ".join(unmatched[:6]) + ("…" if len(unmatched) > 6 else "")
            message += f" No texture with the same name for: {shown}. Drop a file on a card to assign it by hand."
        self.notify(message, 12000)

    def _watch(self, path: str, key: TexKey) -> None:
        path = os.path.abspath(path)
        self.watched[os.path.normcase(path)] = key
        self.watch_signatures[os.path.normcase(path)] = self._signature(path)
        if path not in self.watcher.files():
            self.watcher.addPath(path)

    def _stop_watching(self) -> None:
        if self.watcher.files():
            self.watcher.removePaths(self.watcher.files())
        self.watched, self.watch_signatures, self._pending_reloads = {}, {}, set()

    @staticmethod
    def _signature(path: str) -> tuple:
        try:
            stat = os.stat(path)
            return (stat.st_mtime_ns, stat.st_size)
        except OSError:
            return ()

    def _watched_file_changed(self, path: str) -> None:
        norm = os.path.normcase(os.path.abspath(path))
        if norm not in self.watched or norm in self._pending_reloads:
            return
        self._pending_reloads.add(norm)
        QtCore.QTimer.singleShot(500, lambda: self._reload_watched(os.path.abspath(path), 0))

    def _reload_watched(self, path: str, attempt: int) -> None:
        """Editors often save by replacing the file, so wait for it to settle and re-arm the watch."""
        norm = os.path.normcase(path)
        key = self.watched.get(norm)
        entry = self.bundle.entry(key) if self.bundle and key else None
        if entry is None:
            self._pending_reloads.discard(norm)
            return
        signature = self._signature(path)
        loaded = False
        if signature and signature == self.watch_signatures.get(norm):
            loaded = True  # nothing new on disk
        elif signature:
            loaded = self.apply_file(entry, path, quiet=True)
        if not loaded and attempt < 8:
            QtCore.QTimer.singleShot(500, lambda: self._reload_watched(path, attempt + 1))
            return
        self._pending_reloads.discard(norm)
        if loaded:
            self.watch_signatures[norm] = signature
        if os.path.exists(path) and path not in self.watcher.files():
            self.watcher.addPath(path)

    # ------------------------------------------------------------ thumbnail

    def _render_thumbnail_image(self, from_view: bool) -> Image.Image:
        entry = self.bundle.thumbnail_entry
        size = max(512, min(2048, max(entry.width, entry.height) or 1024))
        camera = self.preview.camera.copy() if from_view else portrait_camera(self.scene)
        background = None if entry.supports_alpha else (43, 43, 43)
        return render_offscreen(self.scene, lambda key: self.bundle.render_image(self.bundle.entry(key)),
                                camera, size, size, background)

    def render_thumbnail(self, from_view: bool, automatic: bool = False) -> bool:
        if self.bundle is None or self.scene is None or self.bundle.thumbnail_entry is None:
            return False
        entry = self.bundle.thumbnail_entry
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            image = self._render_thumbnail_image(from_view)
        except Exception as exc:
            QtWidgets.QApplication.restoreOverrideCursor()
            traceback.print_exc()
            if not automatic:
                self.fail("Could not render the thumbnail", exc)
            return False
        QtWidgets.QApplication.restoreOverrideCursor()
        label = "3D render (automatic)" if automatic else ("3D render of your view" if from_view else "3D render (portrait)")
        self.bundle.set_override(entry, image, label, "render-auto" if automatic else "render", keep_size=True)
        self._changed(entry, "The thumbnail now shows a fresh 3D render of the model.")
        return True

    def _sync_auto_thumbnail(self) -> None:
        """Before saving: keep the stored thumbnail in step with the replaced skin textures."""
        entry = self.bundle.thumbnail_entry
        if entry is None or self.scene is None:
            return
        if entry.modified and entry.override_kind != "render-auto":
            return  # the user chose this thumbnail
        look_keys = set(self.scene.texture_keys()) | set(self.scene.probe_keys())
        skin_changed = any(e.modified for e in self.bundle.textures if e.key != entry.key and e.key in look_keys)
        if self.auto_thumb.isChecked() and skin_changed:
            self.render_thumbnail(from_view=False, automatic=True)
        elif entry.override_kind == "render-auto":
            self.bundle.clear_override(entry)
            self._changed(entry, "The original thumbnail is kept.")

    # ----------------------------------------------------------------- save

    def save_as(self) -> None:
        if self.bundle is None or self.worker is not None:
            return
        source = self.bundle.path
        stem = os.path.splitext(os.path.basename(source))[0]
        default = os.path.join(self.settings.value("save_dir", os.path.dirname(source)), f"{stem}_edited.vsfavatar")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save the modified avatar as", default, "VSeeFace avatars (*.vsfavatar)")
        if not path:
            return
        if not os.path.splitext(path)[1]:
            path += ".vsfavatar"
        if os.path.exists(path) and os.path.samefile(path, source):
            self.fail("Choose a new name", "The original avatar is never overwritten. Pick a different file name.")
            return
        self.settings.setValue("save_dir", os.path.dirname(path))
        self.settings.setValue("auto_thumb", "true" if self.auto_thumb.isChecked() else "false")
        self.settings.setValue("keep_size", "true" if self.keep_size.isChecked() else "false")
        self.settings.setValue("compress", "true" if self.compress.isChecked() else "false")

        self._sync_auto_thumbnail()
        self.worker = SaveWorker(self.bundle, path, self.compress.isChecked())
        self.worker.progress.connect(lambda text: self.notify(text, 0))
        self.worker.succeeded.connect(self._save_succeeded)
        self.worker.failed.connect(self._save_failed)
        self.worker.finished.connect(self._save_finished)
        self._update_state()
        self.grid_host.setEnabled(False)
        self.worker.start()

    def _save_succeeded(self, report: str) -> None:
        self.dirty = False
        self.notify(report.splitlines()[0], 15000)
        icon = QtWidgets.QMessageBox.Warning if "Verification problems" in report else QtWidgets.QMessageBox.Information
        QtWidgets.QMessageBox(icon, "Avatar saved", report, QtWidgets.QMessageBox.Ok, self).exec_()

    def _save_failed(self, error: str) -> None:
        self.notify("Saving failed.")
        self.fail("Could not save the avatar", error)

    def _save_finished(self) -> None:
        self.worker = None
        self.grid_host.setEnabled(True)
        self._update_state()

    # --------------------------------------------------------------- report

    def show_report(self) -> None:
        text = self.bundle.report()
        if self.scene is not None:
            text += f"\n\n3D PREVIEW\n  {self.scene.triangle_count:,} triangles in {len(self.scene.batches)} draw batches"
            for material in self.scene.materials:
                glow = ", emission on" if max(material.emission_colour) > 0 else ""
                shader = material.shader or "unknown shader"
                note = ""
                if material.shader in RULE_SHADERS:
                    note = ", shows or hides geometry depending on its textures (reproduced in the preview)"
                elif material.shader and not material.shader.startswith(KNOWN_SHADER_PREFIXES):
                    note = ", custom shader: drawn as a plain textured surface, special effects are not reproduced"
                if material.mode == "hidden":
                    note += ", fed by a render texture: not drawn"
                text += f"\n  material '{material.name}' [{shader}]: {material.mode}{glow}{note}"
            for warning in self.scene.warnings:
                text += f"\n  ! {warning}"
            if self.scene.expressions:
                text += "\n\nEXPRESSIONS"
                for expression in self.scene.expressions:
                    kind = "custom" if expression.custom else "standard"
                    state = "  [on in preview]" if expression.name in self.scene.active_expressions else ""
                    text += f"\n  {expression.name} ({kind}){state}"
                    for line in expression.description.splitlines():
                        text += f"\n      {line}"
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle("Texture report")
        dialog.resize(820, 640)
        layout = QtWidgets.QVBoxLayout(dialog)
        view = QtWidgets.QPlainTextEdit(text)
        view.setReadOnly(True)
        view.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        layout.addWidget(view)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        copy = buttons.addButton("Copy to clipboard", QtWidgets.QDialogButtonBox.ActionRole)
        copy.clicked.connect(lambda: QtWidgets.QApplication.clipboard().setText(text))
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec_()

    # ---------------------------------------------------------- window events

    def dragEnterEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        if any(p.lower().endswith(".vsfavatar") for p in paths) or (self.bundle and any(is_image_file(p) for p in paths)):
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls()]
        avatars = [p for p in paths if p.lower().endswith(".vsfavatar")]
        if avatars:
            self.open_avatar(avatars[0])
        elif self.bundle is not None:
            self._import_matching([p for p in paths if is_image_file(p)], "dropped on the window")
        event.acceptProposedAction()

    def closeEvent(self, event) -> None:
        if self.worker is not None:
            event.ignore()
            self.notify("Still saving. Please wait a moment.")
            return
        if self._confirm_discard():
            event.accept()
        else:
            event.ignore()


def apply_dark_theme(app: QtWidgets.QApplication) -> None:
    app.setStyle("Fusion")
    palette = QtGui.QPalette()
    roles = QtGui.QPalette
    for role, colour in (
        (roles.Window, "#24262c"), (roles.WindowText, "#e4e6eb"), (roles.Base, "#1b1d22"),
        (roles.AlternateBase, "#24262c"), (roles.ToolTipBase, "#2f323a"), (roles.ToolTipText, "#e4e6eb"),
        (roles.Text, "#e4e6eb"), (roles.Button, "#343842"), (roles.ButtonText, "#e4e6eb"),
        (roles.BrightText, "#ffffff"), (roles.Highlight, ACCENT), (roles.HighlightedText, "#0b1220"),
        (roles.Link, ACCENT),
    ):
        palette.setColor(role, QtGui.QColor(colour))
    for role in (roles.Text, roles.ButtonText, roles.WindowText):
        palette.setColor(roles.Disabled, role, QtGui.QColor("#7d838f"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def create_app(argv: List[str]) -> QtWidgets.QApplication:
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling, True)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseHighDpiPixmaps, True)
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_UseDesktopOpenGL, True)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName(APP_NAME)
    apply_dark_theme(app)
    return app


def main() -> int:
    app = create_app(sys.argv)
    window = MainWindow()
    window.show()
    arguments = [a for a in sys.argv[1:] if os.path.isfile(a)]
    if arguments:
        QtCore.QTimer.singleShot(0, lambda: window.open_avatar(arguments[0]))
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
