"""Naruto hand sign detector. Run: python main.py [camera number or video file]"""
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from effects import DURATION, EFFECTS
from jutsu import SequenceTracker, load_jutsu
from signs import SignDetector

HERE = Path(__file__).parent
WINDOW = "Naruto hand signs"
WHITE, GREY, ORANGE, RED = (255, 255, 255), (170, 170, 170), (40, 150, 255), (60, 60, 255)


class BodyTracker:
    """Finds the mouth or a hand, so effects can follow it."""

    def __init__(self):
        def options(kind, name):
            # Bytes, because the library can fail to open Windows paths itself
            data = (HERE / "models" / name).read_bytes()
            return kind(base_options=BaseOptions(model_asset_buffer=data))
        self.face = vision.FaceLandmarker.create_from_options(
            options(vision.FaceLandmarkerOptions, "face_landmarker.task"))
        self.hand = vision.HandLandmarker.create_from_options(
            options(vision.HandLandmarkerOptions, "hand_landmarker.task"))

    def find(self, part, frame):
        """Pixel position of "mouth" or "hand" in the frame, or None."""
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if part == "mouth":
            found, points = self.face.detect(image).face_landmarks, (13, 14)    # inner lips
        else:
            found, points = self.hand.detect(image).hand_landmarks, (0, 9)      # wrist, middle knuckle
        if not found:
            return None
        h, w = frame.shape[:2]
        return (sum(found[0][p].x for p in points) / len(points) * w,
                sum(found[0][p].y for p in points) / len(points) * h)


class App:
    def __init__(self):
        self.jutsu = load_jutsu(HERE / "jutsu.json", EFFECTS)
        self.detector = SignDetector(HERE / "models" / "yolox_nano_with_post.onnx")
        self.body = BodyTracker()
        self.tracker = SequenceTracker(self.jutsu)
        self.active = None      # the jutsu being shown
        self.show_list = False

    def process(self, frame, now):
        """Turn one camera frame into the picture to show."""
        view = cv2.flip(frame, 1)
        if self.active and now - self.started >= DURATION:
            self.active = None
            self.tracker.reset()
        if not self.active:
            sign = self.detector.detect(frame)
            self.active = self.tracker.update(sign, now)
            if not self.active:
                self._draw_progress(view, sign, now)
                return view
            self.started = now
            self.effect = EFFECTS[self.active["effect"]]()
            h, w = view.shape[:2]
            self.at = (w / 2, h * (0.4 if self.effect.anchor == "mouth" else 0.6))

        if self.effect.anchor:
            self.at = self.body.find(self.effect.anchor, view) or self.at
        view = self.effect.draw(view, now - self.started, self.at)
        self._text(view, self.active["name"], 0.12, 1.6, WHITE, centre=True)
        return view

    def _text(self, view, text, y, size, colour, x=0.02, centre=False):
        """Outlined text; x, y and size are relative to the picture."""
        h, w = view.shape[:2]
        scale = size * h / 720
        thick = max(1, round(2 * scale))
        width = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)[0][0]
        at = (int((w - width) / 2 if centre else w * x), int(h * y))
        # Outline by offset copies: a thicker stroke changes the letter widths and drifts out of line
        for dx, dy in ((-2, -2), (-2, 2), (2, -2), (2, 2)):
            cv2.putText(view, text, (at[0] + dx, at[1] + dy), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick, cv2.LINE_AA)
        cv2.putText(view, text, at, cv2.FONT_HERSHEY_DUPLEX, scale, colour, thick, cv2.LINE_AA)

    def _draw_progress(self, view, sign, now):
        h, w = view.shape[:2]
        self._text(view, sign or "No sign", 0.1, 1.5, WHITE if sign else GREY)
        if self.tracker.done:
            self._text(view, " > ".join(self.tracker.done), 0.95, 1, ORANGE)
        self._text(view, "H: jutsu list   Q: quit", 0.05, 0.6, GREY, x=0.78)
        if self.tracker.failed_at is not None and now - self.tracker.failed_at < 0.4:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), RED, h // 40)
            self._text(view, "Sequence reset", 0.88, 1, RED)
        if self.show_list:
            for i, j in enumerate(self.jutsu):
                self._text(view, j["name"], 0.22 + i * 0.13, 0.9, ORANGE)
                self._text(view, " > ".join(j["signs"]), 0.27 + i * 0.13, 0.7, WHITE)


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "0"
    if source.isdigit():
        capture = cv2.VideoCapture(int(source), cv2.CAP_DSHOW)
        capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # full frame rate over USB
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        sys.exit(f"Can't open camera or video '{source}'. Is the webcam plugged in, and not used by another app?")

    app = App()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, 1280, 720)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("The camera or video stopped sending pictures.")
                break
            cv2.imshow(WINDOW, app.process(frame, time.monotonic()))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("h"), ord("H")):
                app.show_list = not app.show_list
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
