"""Webcam hand tracking and user-calibrated SVM gesture recognition."""

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


GESTURES = ("open", "pinch", "fist")
SAMPLES_PER_GESTURE = 256
FEATURE_COUNT = 210
CALIBRATION_VERSION = 1
DEFAULT_CALIBRATION = Path(__file__).resolve().parents[1] / "assets" / "hand_calibration.json"


@dataclass(frozen=True)
class Hand:
    identity: str
    gesture: str
    position: tuple[float, float]
    landmarks: object


class GestureMotion:
    """Convert successive matching gestures into bounded incremental motion."""

    def __init__(self, smoothing: float = 0.3, stable_frames: int = 2) -> None:
        if not math.isfinite(smoothing) or not 0 < smoothing <= 1:
            raise ValueError("Smoothing must be greater than 0 and at most 1.")
        if stable_frames < 1:
            raise ValueError("Stable frames must be at least 1.")
        self.smoothing = smoothing
        self.stable_frames = stable_frames
        self.reset()

    def reset(self) -> None:
        self.key = None
        self.count = 0
        self.filtered = None
        self.raw = None

    def update(self, hands: list[Hand]) -> tuple[str, tuple[float, ...]] | None:
        pinches = [hand for hand in hands if hand.gesture == "pinch"]
        fists = [hand for hand in hands if hand.gesture == "fist"]
        if len(pinches) == 2 and not fists:
            mode = "zoom"
            active = sorted(pinches, key=lambda hand: hand.identity)
            value = (math.dist(active[0].position, active[1].position),)
        elif len(pinches) == 1 and not fists:
            mode, active, value = "rotate", pinches, pinches[0].position
        elif len(fists) == 1 and not pinches:
            mode, active, value = "pan", fists, fists[0].position
        else:
            self.reset()
            return None

        key = (mode, tuple(hand.identity for hand in active))
        if self.key != key:
            self.key = key
            self.count = 1
            self.filtered = value
            self.raw = value
            return None
        if any(abs(current - old) > 0.12 for current, old in zip(value, self.raw)):
            self.reset()
            return None
        self.raw = value
        self.count += 1
        if self.count <= self.stable_frames:
            self.filtered = value
            return None
        filtered = tuple(old + self.smoothing * (current - old)
                         for current, old in zip(value, self.filtered))
        delta = tuple(current - old for current, old in zip(filtered, self.filtered))
        self.filtered = filtered
        return mode, delta


@dataclass(frozen=True)
class TrackingSnapshot:
    sequence: int
    generation: int
    captured_at: float
    tracking_ms: float
    fps: float
    frame: np.ndarray
    hands: list[Hand]


class TrackingWorker:
    """Track every camera frame and publish only the newest result."""

    def __init__(self, tracker: "GestureRecogniser") -> None:
        self.tracker = tracker
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.snapshot: TrackingSnapshot | None = None
        self.error: Exception | None = None
        self.thread = threading.Thread(target=self._run, name="hand-tracking", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _run(self) -> None:
        sequence = 0
        generation = 0
        signature = None
        last_time = None
        fps = 0.0
        try:
            while not self.stop_event.is_set():
                start = time.monotonic()
                frame, hands, _ = self.tracker.read()
                now = time.monotonic()
                current = tuple(sorted((hand.identity, hand.gesture) for hand in hands))
                if current != signature:
                    generation += 1
                    signature = current
                if last_time is not None and now > last_time:
                    instantaneous = 1.0 / (now - last_time)
                    fps = instantaneous if fps == 0 else 0.2 * instantaneous + 0.8 * fps
                last_time = now
                sequence += 1
                snapshot = TrackingSnapshot(sequence, generation, now,
                                            (now - start) * 1000, fps, frame, hands)
                with self.lock:
                    self.snapshot = snapshot
        except Exception as exc:
            with self.lock:
                self.error = exc

    def latest(self) -> TrackingSnapshot | None:
        with self.lock:
            if self.error is not None:
                raise RuntimeError("Hand tracking failed.") from self.error
            return self.snapshot

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=3)
        if self.thread.is_alive():
            raise RuntimeError("Camera tracking did not stop within 3 seconds.")


def landmark_features(landmarks: object) -> np.ndarray:
    """Return translation-, scale-, and rotation-invariant 3D distances."""
    points = np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float64)
    if points.shape != (21, 3):
        raise ValueError("A hand must contain exactly 21 landmarks.")
    scale = np.linalg.norm(points[0] - points[9])
    if scale < 1e-8:
        raise ValueError("Hand landmarks have zero palm size.")
    rows, columns = np.triu_indices(21, k=1)
    return np.linalg.norm(points[rows] - points[columns], axis=1) / scale


class GestureRecogniser:
    def __init__(self, model_path: Path, camera_index: int = 0):
        if not model_path.is_file():
            raise FileNotFoundError(f"MediaPipe model not found: {model_path}")
        self.camera = cv2.VideoCapture(camera_index)
        if not self.camera.isOpened():
            self.camera.release()
            raise RuntimeError(f"Could not open camera {camera_index}.")
        try:
            options = vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception:
            self.camera.release()
            raise
        self.samples: dict[str, list[np.ndarray]] = {gesture: [] for gesture in GESTURES}
        self.classifier = None
        self.last_timestamp = -1

    def close(self) -> None:
        self.landmarker.close()
        self.camera.release()
        cv2.destroyAllWindows()

    def read(self) -> tuple[np.ndarray, list[Hand], list[np.ndarray]]:
        ok, frame = self.camera.read()
        if not ok:
            raise RuntimeError("Unable to read a frame from the camera.")
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = max(time.monotonic_ns() // 1_000_000, self.last_timestamp + 1)
        self.last_timestamp = timestamp
        result = self.landmarker.detect_for_video(image, timestamp)
        hands = []
        features = []
        for landmarks, world, handedness in zip(
            result.hand_landmarks, result.hand_world_landmarks, result.handedness
        ):
            feature = landmark_features(world)
            label = "uncalibrated"
            if self.classifier is not None:
                label = str(self.classifier.predict(feature.reshape(1, -1))[0])
            # The wrist is less affected by finger motion than a fingertip.
            hands.append(Hand(handedness[0].category_name, label,
                              (landmarks[0].x, landmarks[0].y), landmarks))
            features.append(feature)
        return frame, hands, features

    def train(self) -> None:
        missing = [g for g in GESTURES if len(self.samples[g]) < SAMPLES_PER_GESTURE]
        if missing:
            raise ValueError("Collect more samples for: " + ", ".join(missing))
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC

        x = np.stack([sample for gesture in GESTURES for sample in self.samples[gesture]])
        y = [gesture for gesture in GESTURES for _ in self.samples[gesture]]
        classifier = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
        classifier.fit(x, y)
        self.classifier = classifier

    def save_calibration(self, path: Path) -> None:
        """Save training samples as data, not an executable serialized model."""
        data = {
            "version": CALIBRATION_VERSION,
            "samples": {
                gesture: [sample.tolist() for sample in self.samples[gesture]]
                for gesture in GESTURES
            },
        }
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent, delete=False
            ) as file:
                temporary = Path(file.name)
                json.dump(data, file, allow_nan=False)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, path)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def load_calibration(self, path: Path) -> None:
        try:
            with path.open(encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict) or data.get("version") != CALIBRATION_VERSION:
                raise ValueError("Unsupported calibration format or version.")
            samples = data.get("samples")
            if not isinstance(samples, dict) or set(samples) != set(GESTURES):
                raise ValueError("Calibration must contain all three gestures.")
            parsed = {}
            for gesture in GESTURES:
                values = np.asarray(samples[gesture], dtype=np.float64)
                if (values.ndim != 2 or values.shape[0] < SAMPLES_PER_GESTURE
                        or values.shape[1] != FEATURE_COUNT or not np.isfinite(values).all()):
                    raise ValueError(f"Invalid samples for {gesture}.")
                parsed[gesture] = list(values)
        except (json.JSONDecodeError, TypeError, OverflowError) as exc:
            raise ValueError(f"Invalid calibration file: {exc}") from exc
        old_samples = self.samples
        self.samples = parsed
        try:
            self.train()
        except Exception:
            self.samples = old_samples
            raise

    def calibration_menu(self, path: Path) -> bool:
        """Choose saved calibration or capture a fresh one; return False to quit."""
        status = "Saved calibration found." if path.is_file() else "No saved calibration found."
        while True:
            frame, hands, _ = self.read()
            self.draw(frame, hands)
            lines = (
                status,
                "S: start with saved calibration",
                "C: calibrate / recalibrate   Q: quit",
            )
            for index, line in enumerate(lines):
                cv2.putText(frame, line, (10, 25 + index * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255),
                            1, cv2.LINE_AA)
            cv2.imshow("Hand controls", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty("Hand controls", cv2.WND_PROP_VISIBLE) < 1:
                return False
            if key == ord("s"):
                try:
                    self.load_calibration(path)
                except (OSError, ValueError) as exc:
                    status = f"Cannot load calibration: {exc}"
                    print(status)
                else:
                    return True
            elif key == ord("c"):
                if self.calibrate():
                    self.save_calibration(path)
                    print(f"Calibration saved to {path}")
                    return True
                status = "Calibration cancelled. Existing file was not changed."

    def calibrate(self) -> bool:
        """Collect fresh examples while holding 1, 2, or 3."""
        self.samples = {gesture: [] for gesture in GESTURES}
        print("Calibration: hold 1 for open, 2 for pinch, 3 for fist; press T to train.")
        message = "Hold 1=open  2=pinch  3=fist | T=train | Q=cancel"
        while True:
            frame, hands, features = self.read()
            self.draw(frame, hands)
            counts = "  ".join(f"{g}: {len(self.samples[g])}" for g in GESTURES)
            cv2.putText(frame, message, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, counts, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Hand controls", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty("Hand controls", cv2.WND_PROP_VISIBLE) < 1:
                return False
            if key in (ord("1"), ord("2"), ord("3")):
                gesture = GESTURES[key - ord("1")]
                if len(features) == 1 and len(self.samples[gesture]) < SAMPLES_PER_GESTURE:
                    self.samples[gesture].append(features[0])
                elif len(features) != 1:
                    message = "Show exactly one hand while collecting samples."
            elif key == ord("t"):
                try:
                    self.train()
                except ValueError as exc:
                    message = str(exc)
                else:
                    return True

    @staticmethod
    def draw(frame: np.ndarray, hands: list[Hand]) -> None:
        height, width = frame.shape[:2]
        for hand in hands:
            for point in hand.landmarks:
                cv2.circle(frame, (int(point.x * width), int(point.y * height)),
                           3, (0, 255, 0), -1)
            x, y = hand.position
            cv2.putText(frame, f"{hand.identity}: {hand.gesture}",
                        (max(0, int(x * width) - 40), max(20, int(y * height) - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
