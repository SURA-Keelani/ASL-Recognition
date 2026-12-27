import unittest
import numpy as np
from src.inference import preprocess_bgr, classify, apply_label

class FakeModel:
    def predict(self, x, verbose=0):
        assert x.shape == (1, 64, 64, 3)
        p = np.zeros((1, 29))
        p[0, 0] = 0.9
        p[0, 1] = 0.1
        return p

class InferenceTests(unittest.TestCase):
    def test_preprocess(self):
        img = np.zeros((40, 50, 3), dtype=np.uint8)
        img[..., 0] = 255
        result = preprocess_bgr(img)
        self.assertEqual(result.shape, (64, 64, 3))
        self.assertTrue(np.allclose(result[..., 0], 1))
        self.assertTrue(np.allclose(result[..., 1:], 0))

    def test_threshold(self):
        img = np.zeros((64, 64, 3), dtype=np.float32)
        self.assertEqual(classify(FakeModel(), img)["top3"][0]["label"], "A")
        self.assertFalse(classify(FakeModel(), img, 0.95)["accepted"])

    def test_text_actions(self):
        self.assertEqual(apply_label("A", "B"), "AB")
        self.assertEqual(apply_label("A", "space"), "A ")
        self.assertEqual(apply_label("AB", "del"), "A")
        self.assertEqual(apply_label("A", "nothing"), "A")

if __name__ == "__main__":
    unittest.main()
