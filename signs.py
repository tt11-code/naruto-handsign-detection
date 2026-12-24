"""Recognises the 12 hand signs in a camera frame."""
import cv2
import numpy as np
import onnxruntime

SIGNS = ["Rat", "Ox", "Tiger", "Hare", "Dragon", "Snake", "Horse", "Ram",
         "Monkey", "Bird", "Dog", "Boar"]
# The model's class order: the 12 signs, then three classes we don't use.
CLASS_COUNT = 15
SIZE = 416


def balance_colour(frame):
    """Remove a colour cast, such as yellow lamplight, without changing the brightness."""
    # Brightness is left alone: correcting it too made Ox worse in dim test photos (4 of 20, from 19).
    means = frame.mean(axis=(0, 1)) + 1     # +1 avoids dividing by zero on a black frame
    return np.clip(frame * (means.mean() / means), 0, 255).astype(np.uint8)


class SignDetector:
    def __init__(self, model_path, min_score=0.45):
        self.session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.min_score = min_score

    def _scores(self, image):
        """Best score per class for one 416x416 image."""
        batch = image.transpose(2, 0, 1)[None].astype(np.float32)
        scores = np.zeros(CLASS_COUNT)
        # Each row: batch, class, score, x1, y1, x2, y2
        for row in self.session.run(None, {self.input_name: batch})[0]:
            scores[int(row[1])] = max(scores[int(row[1])], row[2])
        return scores

    def detect(self, frame):
        """Return the sign being made in the frame, or None."""
        h, w = frame.shape[:2]
        views = []
        # Averaging mirrored and zoomed-out views beat a single view on test photos (87% vs 78%).
        for zoom in (1, 0.7):
            ratio = zoom * SIZE / max(h, w)
            small = balance_colour(cv2.resize(frame, (int(w * ratio), int(h * ratio))))
            for view in (small, small[:, ::-1]):
                padded = np.full((SIZE, SIZE, 3), 114, np.uint8)
                padded[:view.shape[0], :view.shape[1]] = view
                views.append(self._scores(padded))
        scores = np.mean(views, axis=0)
        best = int(scores.argmax())
        if best >= len(SIGNS) or scores[best] < self.min_score:
            return None
        return SIGNS[best]
