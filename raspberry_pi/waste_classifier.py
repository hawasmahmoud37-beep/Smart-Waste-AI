"""TFLite / LiteRT waste classifier and multi-frame voting helper."""

from collections import Counter, deque
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter


class WasteClassifier:
    """Runs inference using a LiteRT/TFLite model with internal Rescaling."""

    def __init__(self, model_path: str, labels_path: str) -> None:
        with open(labels_path, "r", encoding="utf-8") as file:
            self.labels: List[str] = [line.strip() for line in file if line.strip()]

        if not self.labels:
            raise ValueError(f"Labels file is empty: {labels_path}")

        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        in_detail = self.interpreter.get_input_details()[0]
        out_detail = self.interpreter.get_output_details()[0]

        self.input_index = int(in_detail["index"])
        self.output_index = int(out_detail["index"])
        self.input_height = int(in_detail["shape"][1])
        self.input_width = int(in_detail["shape"][2])

    def predict(self, bgr_frame: np.ndarray) -> Tuple[str, float, Dict[str, float], float]:
        """Classify a BGR OpenCV frame and return (label, confidence_pct, probs, ms)."""
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.input_width, self.input_height))
        # Model includes an internal Rescaling layer, so pass float32 values in 0..255.
        tensor = np.expand_dims(resized.astype(np.float32), axis=0)

        t0 = time.perf_counter()
        self.interpreter.set_tensor(self.input_index, tensor)
        self.interpreter.invoke()
        infer_ms = (time.perf_counter() - t0) * 1000.0

        raw = self.interpreter.get_tensor(self.output_index)[0]
        probs = {
            self.labels[i]: float(raw[i]) * 100.0
            for i in range(min(len(self.labels), len(raw)))
        }
        best_idx = int(np.argmax(raw))
        best_label = self.labels[best_idx]
        best_conf = float(raw[best_idx]) * 100.0
        return best_label, best_conf, probs, infer_ms


class FrameVoter:
    """Smooths frame predictions with multi-frame voting and prevents duplicate sorts."""

    def __init__(
        self,
        window_size: int = 5,
        min_votes: int = 4,
        confidence_threshold: float = 75.0,
        cooldown_sec: float = 4.0,
    ) -> None:
        self.window_size = window_size
        self.min_votes = min_votes
        self.confidence_threshold = confidence_threshold
        self.cooldown_sec = cooldown_sec
        self._history: deque = deque(maxlen=window_size)
        self._last_sorted_label: Optional[str] = None
        self._last_sort_time: float = 0.0

    def reset_history(self) -> None:
        self._history.clear()

    def update(self, label: str, confidence: float) -> Tuple[Optional[str], float, int]:
        """Add one frame prediction; return (voted_label, avg_conf, vote_count)."""
        if confidence >= self.confidence_threshold:
            self._history.append((label, confidence))
        else:
            self._history.append(("_low_", confidence))

        valid_votes = [lbl for lbl, _ in self._history if lbl != "_low_"]
        if not valid_votes:
            return None, 0.0, 0

        top_label, count = Counter(valid_votes).most_common(1)[0]
        avg_conf = sum(c for lbl, c in self._history if lbl == top_label) / count

        if count < self.min_votes:
            return None, avg_conf, count

        return top_label, avg_conf, count

    def can_trigger_sort(self, voted_label: Optional[str]) -> bool:
        """Check cooldown and duplicate prevention before triggering a sort cycle."""
        if not voted_label:
            return False

        elapsed = time.monotonic() - self._last_sort_time
        if elapsed < self.cooldown_sec:
            return False

        # Allow immediate re-sort if a different material appears after cooldown;
        # require longer gap (2x cooldown) if the exact same object remains in view.
        if voted_label == self._last_sorted_label and elapsed < (self.cooldown_sec * 2.0):
            return False

        return True

    def mark_sorted(self, label: str) -> None:
        self._last_sorted_label = label
        self._last_sort_time = time.monotonic()
        self._history.clear()
