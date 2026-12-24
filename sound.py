"""Jutsu sounds, generated from filtered noise and played with Windows' own player."""
import tempfile
import wave
import winsound
from pathlib import Path

import numpy as np

RATE = 44100


def _noise(count, low, high):
    """Noise between two pitches, at a steady loudness."""
    spectrum = np.fft.rfft(np.random.default_rng(1).normal(size=count))
    pitch = np.fft.rfftfreq(count, 1 / RATE)
    # 1/pitch makes it deep and roaring rather than hissing
    spectrum *= 1 / np.maximum(pitch, low) / (1 + (pitch / high) ** 4) * (pitch > low / 2)
    sound = np.fft.irfft(spectrum, count)
    return sound / sound.std()


def fire_roar():
    """Breath in, whoomp, roar with crackles, then fade: matches the timing in fire.py."""
    t = np.arange(int(4.5 * RATE)) / RATE
    count = len(t)
    breath = _noise(count, 500, 3000) * np.interp(t, [0, 0.4, 0.5], [0, 0.12, 0])
    since = np.maximum(t - 0.5, 0)
    whoomp = np.sin(2 * np.pi * (38 * since + 9 * (1 - np.exp(-6 * since)))) * np.exp(-3.5 * since) * (t > 0.5)
    flutter = 1 + 0.25 * np.interp(t, np.arange(0, 5, 0.07), np.random.default_rng(2).uniform(-1, 1, 72))
    roar = _noise(count, 60, 1800) * flutter * np.interp(t, [0.48, 0.65, 1.5, 3.5, 4.4], [0, 0.3, 0.25, 0.22, 0])
    pops = (np.random.default_rng(4).random(count) < 14 / RATE) * np.interp(t, [0.6, 1, 3.8, 4.4], [0, 1, 1, 0])
    crackle = np.convolve(pops, np.exp(-np.arange(400) / 60), "same") * _noise(count, 1500, 9000) * 0.3
    return np.tanh(breath + whoomp * 0.9 + roar + crackle) * 0.8


def chidori():
    """Rising buzz, a zap, then crackle and the chirping of a thousand birds: matches lightning.py."""
    rng = np.random.default_rng(6)
    t = np.arange(int(4 * RATE)) / RATE
    count = len(t)
    level = np.interp(t, [0, 0.35, 0.42, 0.9, 3.4, 3.9], [0, 0.25, 1, 0.75, 0.75, 0])
    hum = np.tanh(3 * np.sin(2 * np.pi * 100 * t) + 2 * np.sin(2 * np.pi * 151 * t)) * 0.1
    # Each crackle is a sharp burst that dies in a few milliseconds
    snaps = (rng.random(count) < 90 / RATE) * rng.uniform(0.2, 1, count) ** 2
    crackle = np.convolve(snaps, np.exp(-np.arange(900) / 130))[:count] * _noise(count, 1200, 9000) * 0.45
    birds = np.zeros(count)
    for start in np.sort(rng.uniform(0.45, 3.5, 110)):
        n = int(rng.uniform(0.03, 0.07) * RATE)
        pitch = rng.uniform(2600, 4800) * np.linspace(1, rng.uniform(0.7, 1.4), n)
        i = int(start * RATE)
        birds[i:i + n] += np.sin(2 * np.pi * np.cumsum(pitch) / RATE) * np.hanning(n) * rng.uniform(0.05, 0.16)
    since = np.maximum(t - 0.4, 0)
    zap = _noise(count, 200, 6000) * np.exp(-9 * since) * (t > 0.4) * 0.5
    return np.tanh((hum + crackle + birds) * level + zap) * 0.75


def smoke_boom():
    """A low rumble, a deep boom, then a long hiss: matches smoke.py."""
    t = np.arange(int(4 * RATE)) / RATE
    count = len(t)
    since = np.maximum(t - 0.3, 0)
    rumble = _noise(count, 30, 200) * np.interp(t, [0, 0.3, 0.35], [0, 0.2, 0])
    boom = np.sin(2 * np.pi * (34 * since + 7 * (1 - np.exp(-7 * since)))) * np.exp(-2.8 * since) * (t > 0.3)
    burst = _noise(count, 80, 2500) * np.exp(-5 * since) * np.interp(t, [0.29, 0.31], [0, 0.5])
    hiss = _noise(count, 600, 4000) * np.interp(t, [0.3, 0.6, 1.7, 3.9], [0, 0.16, 0.09, 0])
    return np.tanh(rumble + boom + burst + hiss) * 0.85


SOUNDS = {"fire": fire_roar, "lightning": chidori, "smoke": smoke_boom}


class Player:
    def __init__(self):
        self.muted = False
        # Windows can only play in the background from a file
        self._folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        for name, make in SOUNDS.items():
            with wave.open(str(self._path(name)), "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(RATE)
                f.writeframes((make() * 32767).astype("<i2").tobytes())

    def _path(self, name):
        return Path(self._folder.name) / f"{name}.wav"

    def play(self, name):
        if name in SOUNDS and not self.muted:
            try:
                winsound.PlaySound(str(self._path(name)), winsound.SND_FILENAME | winsound.SND_ASYNC)
            except RuntimeError:
                pass    # no speakers: the effect still plays

    def stop(self):
        winsound.PlaySound(None, 0)

    def toggle_mute(self):
        self.muted = not self.muted
        if self.muted:
            self.stop()
