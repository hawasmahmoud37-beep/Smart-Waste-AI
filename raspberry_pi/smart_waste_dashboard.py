"""Smart Waste AI - 1024x600 Touchscreen Dashboard for Raspberry Pi."""

import subprocess
import sys
import time
from typing import Dict, Optional

import cv2
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import config
from motor_controller import MotorController
from waste_classifier import FrameVoter, WasteClassifier

STATUS_STYLES = {
    "Ready": ("#10B981", "#064E3B", "READY"),
    "Analyzing": ("#38BDF8", "#0C4A6E", "ANALYZING"),
    "Sorting": ("#F59E0B", "#78350F", "SORTING"),
    "Returning": ("#A855F7", "#4C1D95", "RETURNING"),
    "Done": ("#22C55E", "#14532D", "DONE"),
    "Error": ("#EF4444", "#7F1D1D", "ERROR"),
}


def read_undervoltage_flag() -> Optional[str]:
    """Read Raspberry Pi throttled status flags via vcgencmd if available."""
    try:
        out = subprocess.check_output(["vcgencmd", "get_throttled"], text=True, timeout=1.0).strip()
        if "=" in out:
            val = int(out.split("=", 1)[1], 16)
            if val & 0x1:
                return "LOW VOLTAGE NOW"
            if val & 0x10000:
                return "Under-voltage occurred"
        return "Power OK"
    except Exception:
        return None


class VisionWorker(QThread):
    """Captures camera frames, runs LiteRT inference, and executes sorting cycles."""

    frame_ready = pyqtSignal(QImage, float, float)
    prediction_ready = pyqtSignal(str, float, dict, int, int)
    status_changed = pyqtSignal(str, str)
    sort_completed = pyqtSignal(str, float)

    def __init__(self) -> None:
        super().__init__()
        self._running = True
        self.auto_sort = True
        self.confidence_threshold = config.DEFAULT_CONFIDENCE_THRESHOLD
        self._manual_sort_requested = False
        self._home_requested = False

        self.classifier: Optional[WasteClassifier] = None
        self.voter = FrameVoter(
            window_size=config.VOTING_WINDOW,
            min_votes=config.MIN_VOTES_REQUIRED,
            confidence_threshold=self.confidence_threshold,
            cooldown_sec=config.DUPLICATE_COOLDOWN_SEC,
        )
        self.motor = MotorController(
            enabled=config.MOTOR_ENABLED,
            gpio_pins=config.MOTOR_GPIO_PINS,
            bin_steps=config.BIN_STEPS,
            step_delay=config.MOTOR_STEP_DELAY_SEC,
            hold_at_bin_sec=config.MOTOR_HOLD_AT_BIN_SEC,
        )

    def set_threshold(self, value: float) -> None:
        self.confidence_threshold = max(30.0, min(95.0, value))
        self.voter.confidence_threshold = self.confidence_threshold

    def request_manual_sort(self) -> None:
        self._manual_sort_requested = True

    def request_home(self) -> None:
        self._home_requested = True

    def stop(self) -> None:
        self._running = False
        self.wait(3000)

    def _open_camera(self) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
        return cap

    def run(self) -> None:
        try:
            self.classifier = WasteClassifier(config.MODEL_PATH, config.LABELS_PATH)
        except Exception as exc:
            self.status_changed.emit("Error", f"Model load failed: {exc}")
            return

        camera = self._open_camera()
        if camera is None:
            self.status_changed.emit("Error", "Camera not detected on /dev/video0")

        self.status_changed.emit("Ready", "System Ready")
        last_fps_time = time.perf_counter()
        frame_counter = 0
        fps = 0.0
        last_label = "-"
        last_conf = 0.0

        while self._running:
            if self._home_requested:
                self._home_requested = False
                try:
                    self.motor.home(lambda s: self.status_changed.emit(s, f"Motor {s}"))
                    self.voter.reset_history()
                except Exception as exc:
                    self.status_changed.emit("Error", f"Motor error: {exc}")

            if camera is None or not camera.isOpened():
                self.status_changed.emit("Error", "Reconnecting camera...")
                time.sleep(1.5)
                camera = self._open_camera()
                if camera is not None:
                    self.status_changed.emit("Ready", "Camera reconnected")
                continue

            ok, frame = camera.read()
            if not ok or frame is None:
                camera.release()
                camera = None
                self.status_changed.emit("Error", "Camera capture failed")
                continue

            try:
                label, conf, probs, infer_ms = self.classifier.predict(frame)
                last_label, last_conf = label, conf
            except Exception as exc:
                self.status_changed.emit("Error", f"Inference error: {exc}")
                time.sleep(0.5)
                continue

            frame_counter += 1
            now = time.perf_counter()
            if now - last_fps_time >= 1.0:
                fps = frame_counter / (now - last_fps_time)
                frame_counter = 0
                last_fps_time = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
            self.frame_ready.emit(qimg, fps, infer_ms)

            voted_label, voted_conf, vote_count = self.voter.update(label, conf)
            self.prediction_ready.emit(label, conf, probs, vote_count, config.VOTING_WINDOW)

            should_sort = False
            sort_label = label
            sort_conf = conf

            if self._manual_sort_requested:
                self._manual_sort_requested = False
                should_sort = True
            elif self.auto_sort and voted_label and self.voter.can_trigger_sort(voted_label):
                should_sort = True
                sort_label = voted_label
                sort_conf = voted_conf

            if should_sort:
                try:
                    self.motor.sort_to_bin(
                        sort_label,
                        on_state=lambda s: self.status_changed.emit(
                            s, f"{s}: {sort_label.upper()}"
                        ),
                    )
                    self.voter.mark_sorted(sort_label)
                    self.sort_completed.emit(sort_label, sort_conf)
                    time.sleep(0.8)
                    if self._running:
                        self.status_changed.emit("Ready", "Ready for next item")
                except Exception as exc:
                    self.status_changed.emit("Error", f"Motor error: {exc}")
            else:
                if conf >= self.confidence_threshold:
                    self.status_changed.emit(
                        "Analyzing",
                        f"Voting {vote_count}/{config.VOTING_WINDOW}: {label.upper()}",
                    )
                else:
                    self.status_changed.emit("Ready", "Waiting for item...")

        if camera is not None:
            camera.release()
        self.motor.cleanup()


class SmartWasteDashboard(QMainWindow):
    """Main 1024x600 touchscreen interface for Smart Waste AI."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SMART WASTE AI")
        self.setFixedSize(1024, 600)

        self.counts: Dict[str, int] = {lbl: 0 for lbl in config.CLASS_META}
        self.count_labels: Dict[str, QLabel] = {}
        self.prob_bars: Dict[str, QProgressBar] = {}

        self._build_ui()
        self._apply_styles()

        self.worker = VisionWorker()
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.prediction_ready.connect(self._on_prediction)
        self.worker.status_changed.connect(self._on_status)
        self.worker.sort_completed.connect(self._on_sort_completed)
        self.worker.start()

        self.power_timer = QTimer(self)
        self.power_timer.timeout.connect(self._refresh_power_badge)
        self.power_timer.start(8000)
        self._refresh_power_badge()

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(12, 10, 12, 10)
        main_layout.setSpacing(10)

        # Header Bar
        header = QFrame()
        header.setObjectName("HeaderCard")
        header.setFixedHeight(58)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(14, 6, 14, 6)
        h_lay.setSpacing(10)

        title = QLabel("SMART WASTE AI")
        title.setObjectName("AppTitle")
        h_lay.addWidget(title)

        mode_text = "MOTOR: LIVE" if config.MOTOR_ENABLED else "MOTOR: SAFE SIM"
        self.mode_badge = QLabel(mode_text)
        self.mode_badge.setObjectName("ModeBadge")
        h_lay.addWidget(self.mode_badge)

        self.power_badge = QLabel("PWR: --")
        self.power_badge.setObjectName("PowerBadge")
        h_lay.addWidget(self.power_badge)

        h_lay.addStretch()

        self.perf_label = QLabel("0.0 FPS | 0 ms")
        self.perf_label.setObjectName("PerfLabel")
        h_lay.addWidget(self.perf_label)

        self.status_badge = QLabel("READY")
        self.status_badge.setAlignment(Qt.AlignCenter)
        self.status_badge.setFixedSize(145, 38)
        h_lay.addWidget(self.status_badge)

        exit_btn = QPushButton("X")
        exit_btn.setObjectName("ExitBtn")
        exit_btn.setFixedSize(40, 38)
        exit_btn.clicked.connect(self.close)
        h_lay.addWidget(exit_btn)

        main_layout.addWidget(header)

        # Body Split (Left: Camera + Status Footer, Right: AI Result + Counters + Touch Controls)
        body = QHBoxLayout()
        body.setSpacing(12)

        # Left column
        left_col = QVBoxLayout()
        left_col.setSpacing(8)

        cam_card = QFrame()
        cam_card.setObjectName("PanelCard")
        cam_lay = QVBoxLayout(cam_card)
        cam_lay.setContentsMargins(8, 8, 8, 8)

        self.video_label = QLabel("Starting camera...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setFixedSize(560, 420)
        self.video_label.setObjectName("VideoFeed")
        cam_lay.addWidget(self.video_label)
        left_col.addWidget(cam_card)

        # Confirmation / Activity Banner
        banner = QFrame()
        banner.setObjectName("PanelCard")
        banner.setFixedHeight(74)
        b_lay = QHBoxLayout(banner)
        b_lay.setContentsMargins(14, 6, 14, 6)

        self.activity_label = QLabel("System initialized. Place waste item in front of camera.")
        self.activity_label.setObjectName("ActivityText")
        self.activity_label.setWordWrap(True)
        b_lay.addWidget(self.activity_label)

        left_col.addWidget(banner)
        body.addLayout(left_col, 3)

        # Right column
        right_col = QVBoxLayout()
        right_col.setSpacing(8)

        # Detected Class + Confidence Card
        pred_card = QFrame()
        pred_card.setObjectName("PanelCard")
        p_lay = QVBoxLayout(pred_card)
        p_lay.setContentsMargins(14, 10, 14, 10)
        p_lay.setSpacing(6)

        sub = QLabel("DETECTED MATERIAL")
        sub.setObjectName("SectionTitle")
        p_lay.addWidget(sub)

        top_row = QHBoxLayout()
        self.class_label = QLabel("--")
        self.class_label.setObjectName("DetectedClass")
        top_row.addWidget(self.class_label)
        top_row.addStretch()

        self.conf_label = QLabel("0.0%")
        self.conf_label.setObjectName("ConfidenceValue")
        top_row.addWidget(self.conf_label)
        p_lay.addLayout(top_row)

        self.conf_bar = QProgressBar()
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)
        self.conf_bar.setTextVisible(False)
        self.conf_bar.setFixedHeight(14)
        p_lay.addWidget(self.conf_bar)

        self.vote_label = QLabel(f"Multi-frame Vote: 0/{config.VOTING_WINDOW}")
        self.vote_label.setObjectName("VoteInfo")
        p_lay.addWidget(self.vote_label)

        right_col.addWidget(pred_card)

        # Bins Counter & Future Bin-Full Sensor Grid
        bins_card = QFrame()
        bins_card.setObjectName("PanelCard")
        bins_lay = QVBoxLayout(bins_card)
        bins_lay.setContentsMargins(12, 8, 12, 8)
        bins_lay.setSpacing(6)

        b_title = QLabel("SORTING BINS (COUNT / STATUS)")
        b_title.setObjectName("SectionTitle")
        bins_lay.addWidget(b_title)

        grid = QGridLayout()
        grid.setSpacing(6)
        for idx, (lbl, meta) in enumerate(config.CLASS_META.items()):
            tile = QFrame()
            tile.setObjectName("BinTile")
            t_lay = QVBoxLayout(tile)
            t_lay.setContentsMargins(8, 5, 8, 5)
            t_lay.setSpacing(2)

            name_lbl = QLabel(f"{lbl.upper()} ({meta['ar']})")
            name_lbl.setStyleSheet(f"color: {meta['color']}; font-weight: bold; font-size: 11px;")
            t_lay.addWidget(name_lbl)

            cnt_lbl = QLabel("Sorted: 0  |  OK")
            cnt_lbl.setStyleSheet("color: #E2E8F0; font-size: 12px; font-weight: bold;")
            t_lay.addWidget(cnt_lbl)

            self.count_labels[lbl] = cnt_lbl
            grid.addWidget(tile, idx // 2, idx % 2)

        bins_lay.addLayout(grid)
        right_col.addWidget(bins_card)

        # Touchscreen Controls Card
        ctrl_card = QFrame()
        ctrl_card.setObjectName("PanelCard")
        c_lay = QVBoxLayout(ctrl_card)
        c_lay.setContentsMargins(12, 8, 12, 8)
        c_lay.setSpacing(8)

        # Threshold row
        th_row = QHBoxLayout()
        th_lbl = QLabel("Threshold:")
        th_lbl.setObjectName("SectionTitle")
        th_row.addWidget(th_lbl)

        minus_btn = QPushButton("-")
        minus_btn.setObjectName("TouchBtn")
        minus_btn.setFixedSize(48, 40)
        minus_btn.clicked.connect(lambda: self._adjust_threshold(-config.MIN_CONFIDENCE_STEP))
        th_row.addWidget(minus_btn)

        self.thresh_val_lbl = QLabel(f"{int(config.DEFAULT_CONFIDENCE_THRESHOLD)}%")
        self.thresh_val_lbl.setAlignment(Qt.AlignCenter)
        self.thresh_val_lbl.setStyleSheet("color: #F8FAFC; font-size: 16px; font-weight: bold;")
        self.thresh_val_lbl.setFixedWidth(56)
        th_row.addWidget(self.thresh_val_lbl)

        plus_btn = QPushButton("+")
        plus_btn.setObjectName("TouchBtn")
        plus_btn.setFixedSize(48, 40)
        plus_btn.clicked.connect(lambda: self._adjust_threshold(config.MIN_CONFIDENCE_STEP))
        th_row.addWidget(plus_btn)

        th_row.addStretch()
        c_lay.addLayout(th_row)

        # Action buttons row
        act_row = QHBoxLayout()
        act_row.setSpacing(8)

        self.auto_btn = QPushButton("AUTO: ON")
        self.auto_btn.setObjectName("AutoBtnOn")
        self.auto_btn.setFixedHeight(46)
        self.auto_btn.clicked.connect(self._toggle_auto)
        act_row.addWidget(self.auto_btn)

        sort_btn = QPushButton("SORT NOW")
        sort_btn.setObjectName("PrimaryBtn")
        sort_btn.setFixedHeight(46)
        sort_btn.clicked.connect(self._trigger_sort)
        act_row.addWidget(sort_btn)

        home_btn = QPushButton("HOME")
        home_btn.setObjectName("TouchBtn")
        home_btn.setFixedHeight(46)
        home_btn.clicked.connect(self._trigger_home)
        act_row.addWidget(home_btn)

        c_lay.addLayout(act_row)
        right_col.addWidget(ctrl_card)

        body.addLayout(right_col, 2)
        main_layout.addLayout(body)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0B1120;
                color: #F8FAFC;
                font-family: 'DejaVu Sans', sans-serif;
            }
            #HeaderCard, #PanelCard {
                background-color: #111827;
                border: 1px solid #1E293B;
                border-radius: 12px;
            }
            #BinTile {
                background-color: #0F172A;
                border: 1px solid #1E293B;
                border-radius: 8px;
            }
            #AppTitle {
                font-size: 20px;
                font-weight: bold;
                color: #38BDF8;
                letter-spacing: 1px;
            }
            #ModeBadge {
                background-color: #1E293B;
                color: #FBBF24;
                border-radius: 8px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: bold;
            }
            #PowerBadge {
                background-color: #1E293B;
                color: #94A3B8;
                border-radius: 8px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: bold;
            }
            #PerfLabel {
                color: #94A3B8;
                font-size: 12px;
                font-weight: bold;
            }
            #VideoFeed {
                background-color: #020617;
                border-radius: 8px;
                color: #64748B;
                font-size: 15px;
            }
            #SectionTitle {
                color: #94A3B8;
                font-size: 11px;
                font-weight: bold;
                letter-spacing: 1px;
            }
            #DetectedClass {
                font-size: 26px;
                font-weight: bold;
                color: #F8FAFC;
            }
            #ConfidenceValue {
                font-size: 24px;
                font-weight: bold;
                color: #38BDF8;
            }
            #VoteInfo {
                color: #CBD5E1;
                font-size: 12px;
            }
            #ActivityText {
                color: #E2E8F0;
                font-size: 14px;
                font-weight: bold;
            }
            QProgressBar {
                background-color: #1E293B;
                border-radius: 7px;
            }
            QProgressBar::chunk {
                background-color: #38BDF8;
                border-radius: 7px;
            }
            QPushButton#TouchBtn {
                background-color: #1E293B;
                color: #F8FAFC;
                border: 1px solid #334155;
                border-radius: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton#TouchBtn:pressed {
                background-color: #334155;
            }
            QPushButton#PrimaryBtn {
                background-color: #0284C7;
                color: #FFFFFF;
                border-radius: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton#PrimaryBtn:pressed {
                background-color: #0369A1;
            }
            QPushButton#AutoBtnOn {
                background-color: #059669;
                color: #FFFFFF;
                border-radius: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton#AutoBtnOff {
                background-color: #475569;
                color: #E2E8F0;
                border-radius: 10px;
                font-size: 14px;
                font-weight: bold;
            }
            QPushButton#ExitBtn {
                background-color: #991B1B;
                color: #FFFFFF;
                border-radius: 8px;
                font-size: 14px;
                font-weight: bold;
            }
            """
        )

    def _on_frame(self, qimg: QImage, fps: float, infer_ms: float) -> None:
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.FastTransformation
        )
        self.video_label.setPixmap(pix)
        self.perf_label.setText(f"{fps:.1f} FPS | {infer_ms:.0f} ms")

    def _on_prediction(
        self, label: str, conf: float, _probs: dict, votes: int, window: int
    ) -> None:
        meta = config.CLASS_META.get(label, {"ar": "", "color": "#38BDF8"})
        ar = f" ({meta['ar']})" if meta["ar"] else ""
        self.class_label.setText(f"{label.upper()}{ar}")
        self.class_label.setStyleSheet(
            f"font-size: 24px; font-weight: bold; color: {meta['color']};"
        )
        self.conf_label.setText(f"{conf:.1f}%")
        self.conf_bar.setValue(int(round(conf)))
        self.vote_label.setText(f"Multi-frame Vote: {votes}/{window}")

    def _on_status(self, state: str, message: str) -> None:
        fg, bg, text = STATUS_STYLES.get(state, ("#94A3B8", "#1E293B", state.upper()))
        self.status_badge.setText(text)
        self.status_badge.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 2px solid {fg}; "
            "border-radius: 10px; font-size: 13px; font-weight: bold;"
        )
        self.activity_label.setText(message)

    def _on_sort_completed(self, label: str, conf: float) -> None:
        if label in self.counts:
            self.counts[label] += 1
            self.count_labels[label].setText(f"Sorted: {self.counts[label]}  |  OK")
        self.activity_label.setText(f"Done: Sorted {label.upper()} ({conf:.1f}% confidence)")

    def _adjust_threshold(self, delta: float) -> None:
        new_val = max(30.0, min(95.0, self.worker.confidence_threshold + delta))
        self.worker.set_threshold(new_val)
        self.thresh_val_lbl.setText(f"{int(new_val)}%")

    def _toggle_auto(self) -> None:
        self.worker.auto_sort = not self.worker.auto_sort
        if self.worker.auto_sort:
            self.auto_btn.setText("AUTO: ON")
            self.auto_btn.setObjectName("AutoBtnOn")
        else:
            self.auto_btn.setText("AUTO: PAUSED")
            self.auto_btn.setObjectName("AutoBtnOff")
        self.auto_btn.style().unpolish(self.auto_btn)
        self.auto_btn.style().polish(self.auto_btn)

    def _trigger_sort(self) -> None:
        self.worker.request_manual_sort()

    def _trigger_home(self) -> None:
        self.worker.request_home()

    def _refresh_power_badge(self) -> None:
        status = read_undervoltage_flag()
        if not status:
            return
        self.power_badge.setText(f"PWR: {status}")
        if "NOW" in status:
            self.power_badge.setStyleSheet(
                "background-color: #7F1D1D; color: #FCA5A5; border-radius: 8px; "
                "padding: 4px 10px; font-size: 11px; font-weight: bold;"
            )
        elif "occurred" in status:
            self.power_badge.setStyleSheet(
                "background-color: #78350F; color: #FDE68A; border-radius: 8px; "
                "padding: 4px 10px; font-size: 11px; font-weight: bold;"
            )
        else:
            self.power_badge.setStyleSheet(
                "background-color: #14532D; color: #86EFAC; border-radius: 8px; "
                "padding: 4px 10px; font-size: 11px; font-weight: bold;"
            )

    def closeEvent(self, event) -> None:
        self.worker.stop()
        event.accept()


def main() -> None:
    app = QApplication(sys.argv)
    app.setFont(QFont("DejaVu Sans", 10))
    win = SmartWasteDashboard()
    win.showFullScreen()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
