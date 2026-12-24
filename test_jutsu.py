"""Run: python -m unittest"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from effects import EFFECTS
from gpu import Gpu
from jutsu import SequenceTracker, load_jutsu
from signs import balance_colour
from sound import SOUNDS

JUTSU = load_jutsu(Path(__file__).parent / "jutsu.json", EFFECTS)


class SequenceTest(unittest.TestCase):
    def setUp(self):
        self.tracker = SequenceTracker(JUTSU)
        self.now = 0.0

    def show(self, sign, seconds=0.5):
        """Show a sign at 20 frames per second; returns the jutsu completed, if any."""
        result = None
        for _ in range(round(seconds * 20)):
            self.now += 0.05
            result = self.tracker.update(sign, self.now) or result
        return result

    def test_every_jutsu_completes_on_its_last_sign(self):
        for j in JUTSU:
            results = [self.show(s) for s in j["signs"]]
            self.assertEqual(results, [None] * (len(results) - 1) + [j])
            self.tracker.reset()

    def test_brief_sign_is_ignored(self):
        self.show("Ox", 0.2)
        self.assertEqual(self.tracker.done, [])

    def test_flicker_does_not_break_a_hold_or_sequence(self):
        self.show("Ox", 0.2)
        self.show(None, 0.1)
        self.show("Ox", 0.2)
        self.assertEqual(self.tracker.done, ["Ox"])
        self.show(None, 0.5)
        self.show("Ox")
        self.assertEqual(self.tracker.done, ["Ox"])
        self.assertIsNone(self.tracker.failed_at)

    def test_wrong_sign_resets(self):
        self.show("Ox")
        self.show("Rat")
        self.assertEqual(self.tracker.done, [])
        self.assertIsNotNone(self.tracker.failed_at)

    def test_wrong_sign_can_start_another_jutsu(self):
        self.show("Snake")
        self.show("Boar")
        self.assertEqual(self.tracker.done, ["Boar"])

    def test_timeout_resets(self):
        self.show("Ox")
        self.show(None, 3.5)
        self.assertEqual(self.tracker.done, [])


class ColourTest(unittest.TestCase):
    def test_colour_cast_is_removed(self):
        yellow = np.full((4, 4, 3), (60, 120, 150), np.uint8)
        self.assertLessEqual(np.ptp(balance_colour(yellow)), 2)

    def test_black_frame_is_safe(self):
        self.assertFalse(balance_colour(np.zeros((4, 4, 3), np.uint8)).any())


class EffectTest(unittest.TestCase):
    def test_every_effect_draws_to_the_end(self):
        gpu = Gpu()
        for size in ((720, 1280), (481, 641)):      # odd sizes too, as cameras vary
            frame = np.full((*size, 3), 90, np.uint8)
            person = np.zeros((144, 256), np.uint8)
            for name, kind in EFFECTS.items():
                effect = kind(gpu)
                for t in np.linspace(0, effect.duration, 12):
                    view = effect.draw(frame, t, (size[1] / 2, size[0] / 2), person)
                    self.assertEqual((view.shape, view.dtype), (frame.shape, np.uint8), name)
                    if abs(t - 2) < 0.2:
                        self.assertGreater(np.abs(view.astype(int) - frame).mean(), 5, name)

    def test_sounds_match_their_effect(self):
        for name, make in SOUNDS.items():
            sound = make()
            self.assertAlmostEqual(len(sound) / 44100, EFFECTS[name].duration, places=2)
            self.assertLess(abs(sound).max(), 1)
            self.assertLess(abs(sound[-100:]).max(), 0.05)      # no click at the end


class LoadTest(unittest.TestCase):
    def test_mistakes_are_rejected(self):
        good = {"name": "A", "signs": ["Ox"], "effect": "fire"}
        for bad in ([{**good, "signs": ["Cat"]}], [{**good, "signs": []}], [{**good, "effect": "x"}],
                    [{"name": "A"}], [good, {**good, "name": "B", "signs": ["Ox", "Rat"]}]):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "jutsu.json"
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_jutsu(path, EFFECTS)


if __name__ == "__main__":
    unittest.main()
