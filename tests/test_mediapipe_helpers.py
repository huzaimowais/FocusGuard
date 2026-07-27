import unittest
from types import SimpleNamespace

import test_mediapipe


class TestMediaPipeHelpers(unittest.TestCase):
    def test_get_face_landmarks_returns_none_when_no_face_detected(self):
        results = SimpleNamespace(face_landmarks=[])
        self.assertIsNone(test_mediapipe.get_face_landmarks(results))

    def test_get_face_landmarks_returns_first_face(self):
        face = object()
        results = SimpleNamespace(face_landmarks=[face])
        self.assertIs(test_mediapipe.get_face_landmarks(results), face)


if __name__ == "__main__":
    unittest.main()
