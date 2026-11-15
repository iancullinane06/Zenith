import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pose_recognition import (
    GESTURES,
    SAMPLES_PER_GESTURE,
    GestureMotion,
    GestureRecognizer,
    Hand,
    landmark_features,
)


def hand(gesture, x, y, identity="Left"):
    return Hand(identity, gesture, (x, y), [])


class GestureMotionTests(unittest.TestCase):
    def setUp(self):
        self.motion = GestureMotion()

    def test_rotate_pan_and_reset(self):
        self.assertIsNone(self.motion.update([hand("pinch", 0.2, 0.3)]))
        mode, delta = self.motion.update([hand("pinch", 0.25, 0.32)])
        self.assertEqual(mode, "rotate")
        np.testing.assert_allclose(delta, (0.05, 0.02))
        self.assertIsNone(self.motion.update([hand("fist", 0.25, 0.32)]))
        mode, delta = self.motion.update([hand("fist", 0.26, 0.35)])
        self.assertEqual(mode, "pan")
        np.testing.assert_allclose(delta, (0.01, 0.03))
        self.assertIsNone(self.motion.update([]))
        self.assertIsNone(self.motion.update([hand("fist", 0.26, 0.35)]))

    def test_zoom_order_and_conflicts(self):
        left = hand("pinch", 0.2, 0.5)
        right = hand("pinch", 0.6, 0.5, "Right")
        self.assertIsNone(self.motion.update([left, right]))
        mode, delta = self.motion.update([hand("pinch", 0.65, 0.5, "Right"), left])
        self.assertEqual(mode, "zoom")
        np.testing.assert_allclose(delta, (0.05,))
        self.assertIsNone(self.motion.update([left, hand("fist", 0.6, 0.5, "Right")]))
        self.assertIsNone(self.motion.update([left, right]))

    def test_tracking_jump_and_identity_change(self):
        self.motion.update([hand("pinch", 0.2, 0.3)])
        self.assertIsNone(self.motion.update([hand("pinch", 0.8, 0.3)]))
        self.assertIsNone(self.motion.update([hand("pinch", 0.8, 0.3, "Right")]))
        self.assertIsNone(self.motion.update([hand("open", 0.8, 0.3)]))


class FeatureAndClassifierTests(unittest.TestCase):
    def test_features_are_translation_scale_rotation_invariant(self):
        rng = np.random.default_rng(42)
        points = rng.normal(size=(21, 3))
        def landmarks(values):
            return [SimpleNamespace(x=x, y=y, z=z) for x, y, z in values]
        rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        transformed = 3 * points @ rotation + [4, 5, 6]
        self.assertEqual(landmark_features(landmarks(points)).shape, (210,))
        np.testing.assert_allclose(landmark_features(landmarks(points)),
                                   landmark_features(landmarks(transformed)), atol=1e-12)
        with self.assertRaises(ValueError):
            landmark_features(landmarks(np.zeros((21, 3))))

    def test_calibration_requires_all_poses_and_trains_svm(self):
        recognizer = GestureRecognizer.__new__(GestureRecognizer)
        recognizer.samples = {gesture: [] for gesture in GESTURES}
        recognizer.classifier = None
        with self.assertRaises(ValueError):
            recognizer.train()
        for i, gesture in enumerate(GESTURES):
            recognizer.samples[gesture] = [
                np.full(210, i + j * 0.0001) for j in range(SAMPLES_PER_GESTURE)
            ]
        recognizer.train()
        for i, gesture in enumerate(GESTURES):
            self.assertEqual(recognizer.classifier.predict(np.full((1, 210), i))[0], gesture)


class CalibrationPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.recognizer = GestureRecognizer.__new__(GestureRecognizer)
        self.recognizer.samples = {
            gesture: [np.full(210, i + j * 0.001) for j in range(SAMPLES_PER_GESTURE)]
            for i, gesture in enumerate(GESTURES)
        }
        self.recognizer.classifier = None

    def test_round_trip_retrains_from_saved_samples(self):
        original = self.recognizer.samples
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            self.recognizer.save_calibration(path)
            self.recognizer.samples = {g: [] for g in GESTURES}
            with patch.object(self.recognizer, "train") as train:
                self.recognizer.load_calibration(path)
            train.assert_called_once()
            for gesture in GESTURES:
                np.testing.assert_array_equal(self.recognizer.samples[gesture], original[gesture])

    def test_invalid_files_are_rejected_without_changing_samples(self):
        original = self.recognizer.samples
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            for content in (
                "{",
                json.dumps({"version": 999, "samples": {}}),
                json.dumps({"version": 1, "samples": {g: [[float("nan")] * 210] * 30 for g in GESTURES}}),
                json.dumps({"version": 1, "samples": {g: [[0] * 209] * 30 for g in GESTURES}}),
            ):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.recognizer.load_calibration(path)
                self.assertIs(self.recognizer.samples, original)

    def test_failed_training_restores_previous_samples(self):
        original = self.recognizer.samples
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            self.recognizer.save_calibration(path)
            with patch.object(self.recognizer, "train", side_effect=RuntimeError("failed")):
                with self.assertRaisesRegex(RuntimeError, "failed"):
                    self.recognizer.load_calibration(path)
            self.assertIs(self.recognizer.samples, original)

    def test_menu_reuses_saved_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text("saved", encoding="utf-8")
            with patch.object(self.recognizer, "read", return_value=(np.zeros((100, 500, 3), dtype=np.uint8), [], [])), \
                 patch.object(self.recognizer, "load_calibration") as load, \
                 patch("pose_recognition.cv2.imshow"), \
                 patch("pose_recognition.cv2.waitKey", return_value=ord("s")), \
                 patch("pose_recognition.cv2.getWindowProperty", return_value=1):
                self.assertTrue(self.recognizer.calibration_menu(path))
            load.assert_called_once_with(path)

    def test_cancelled_recalibration_does_not_replace_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            path.write_text("old calibration", encoding="utf-8")
            with patch.object(self.recognizer, "read", return_value=(np.zeros((100, 500, 3), dtype=np.uint8), [], [])), \
                 patch.object(self.recognizer, "calibrate", return_value=False), \
                 patch("pose_recognition.cv2.imshow"), \
                 patch("pose_recognition.cv2.waitKey", side_effect=[ord("c"), ord("q")]), \
                 patch("pose_recognition.cv2.getWindowProperty", return_value=1):
                self.assertFalse(self.recognizer.calibration_menu(path))
            self.assertEqual(path.read_text(encoding="utf-8"), "old calibration")

    def test_new_calibration_is_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            with patch.object(self.recognizer, "read", return_value=(np.zeros((100, 500, 3), dtype=np.uint8), [], [])), \
                 patch.object(self.recognizer, "calibrate", return_value=True), \
                 patch("pose_recognition.cv2.imshow"), \
                 patch("pose_recognition.cv2.waitKey", return_value=ord("c")), \
                 patch("pose_recognition.cv2.getWindowProperty", return_value=1):
                self.assertTrue(self.recognizer.calibration_menu(path))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["version"], 1)


if __name__ == "__main__":
    unittest.main()
