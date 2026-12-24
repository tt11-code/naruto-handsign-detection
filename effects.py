"""Jutsu animations, drawn over the camera frame."""
import cv2
import numpy as np

DURATION = 4.0
SCALE = 4   # effects are drawn at 1/4 size, then enlarged: faster, and softens the edges

rng = np.random.default_rng()


def _strength(t):
    """Fade in fast, fade out over the last second."""
    return min(1, t / 0.2, max(0, DURATION - t))


def _blank(frame):
    return np.zeros((frame.shape[0] // SCALE, frame.shape[1] // SCALE), np.float32)


def _enlarge(layer, frame):
    return cv2.resize(layer, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)


class _Particles:
    def __init__(self):
        self.pos = np.empty((0, 2))
        self.vel = np.empty((0, 2))
        self.age = np.empty(0)
        self.life = np.empty(0)

    def emit(self, count, origin, speed, life):
        angle = rng.uniform(0, 2 * np.pi, count)
        # sqrt spreads the particles evenly over the disc
        speeds = speed * np.sqrt(rng.uniform(0, 1, count))
        self.pos = np.vstack([self.pos, np.tile(origin, (count, 1))])
        self.vel = np.vstack([self.vel, np.stack([np.cos(angle), np.sin(angle)], 1) * speeds[:, None]])
        self.age = np.append(self.age, np.zeros(count))
        self.life = np.append(self.life, rng.uniform(0.6, 1, count) * life)

    def step(self, dt, drag=0.0, lift=0.0):
        self.vel *= max(0, 1 - drag * dt)
        self.vel[:, 1] -= lift * dt
        self.pos += self.vel * dt
        self.age += dt
        alive = self.age < self.life
        self.pos, self.vel, self.age, self.life = (
            a[alive] for a in (self.pos, self.vel, self.age, self.life))

    def draw(self, layer, start_size, end_size):
        for (x, y), age in zip(self.pos, self.age / self.life):
            size = start_size + (end_size - start_size) * age
            cv2.circle(layer, (int(x), int(y)), max(1, int(size)), float(1 - age), -1)


class _Effect:
    anchor = None   # which body part it follows: "mouth", "hand" or None

    def __init__(self):
        self.last_t = 0

    def _dt(self, t):
        dt, self.last_t = min(t - self.last_t, 0.1), t
        return dt


class Fire(_Effect):
    anchor = "mouth"

    def __init__(self):
        super().__init__()
        self.particles = _Particles()

    def draw(self, frame, t, at):
        layer = _blank(frame)
        h = layer.shape[0]
        dt = self._dt(t)
        origin = np.array(at) / SCALE
        if t < DURATION - 0.8:
            self.particles.emit(int(260 * dt) + 1, origin, h * min(1.0, 0.3 + t * 0.5), 0.8)
        self.particles.step(dt, drag=1, lift=h * 0.5)
        for (x, y), (vx, vy), age in zip(self.particles.pos, self.particles.vel,
                                         self.particles.age / self.particles.life):
            # Stretched along their motion, so they read as flames instead of dots
            size = h * (0.02 + 0.09 * age)
            tail = (int(x - vx * 0.12), int(y - vy * 0.12))
            cv2.line(layer, tail, (int(x), int(y)), float(1 - age * 0.75), max(1, int(size)))
        layer = cv2.GaussianBlur(layer, (0, 0), h * 0.018)
        heat = _enlarge(layer, frame) * _strength(t)
        # Blue, green, red: rises through red, orange and yellow to white as heat grows
        glow = np.dstack([np.clip(heat * 2.2 - 1.5, 0, 1), np.clip(heat * 1.7 - 0.35, 0, 1), np.clip(heat * 2.2, 0, 1)])
        cover = np.clip(heat * 1.6, 0, 1)[..., None]
        return (frame * (1 - cover * 0.85) + glow * 255).clip(0, 255).astype(np.uint8)


class Lightning(_Effect):
    anchor = "hand"

    def draw(self, frame, t, at):
        layer = _blank(frame)
        h = layer.shape[0]
        origin = np.array(at) / SCALE
        for _ in range(12):
            angle = rng.uniform(0, 2 * np.pi)
            reach = h * rng.uniform(0.15, 0.55)
            self._bolt(layer, origin, origin + reach * np.array([np.cos(angle), np.sin(angle)]))
        cv2.circle(layer, tuple(int(v) for v in origin), int(h * 0.05), 1.0, -1)
        core = _enlarge(layer, frame)
        glow = _enlarge(cv2.GaussianBlur(layer, (0, 0), h * 0.03), frame) * 2.5
        light = np.dstack([core + glow * 1.3, core + glow * 0.75, core * 0.9 + glow * 0.25])
        strength = _strength(t)
        # Dim the room so the lightning looks bright
        return (frame * (1 - 0.5 * strength) + light * 255 * strength).clip(0, 255).astype(np.uint8)

    @staticmethod
    def _bolt(layer, start, end):
        points = [start, end]
        jitter = np.linalg.norm(end - start) * 0.22
        for _ in range(4):
            split = [points[0]]
            for a, b in zip(points, points[1:]):
                split += [(a + b) / 2 + rng.uniform(-jitter, jitter, 2), b]
            points = split
            jitter /= 2
        cv2.polylines(layer, [np.array(points, np.int32)], False, 1.0, 1, cv2.LINE_AA)


class Smoke(_Effect):
    def __init__(self):
        super().__init__()
        self.particles = None

    def draw(self, frame, t, at):
        layer = _blank(frame)
        h, w = layer.shape
        dt = self._dt(t)
        if self.particles is None:
            self.particles = _Particles()
            self.particles.emit(260, np.array([w / 2, h * 0.55]), h * 2.4, DURATION)
            self.shade = rng.uniform(0.72, 1, 260)
            # Random blotches at several sizes, added together, look like cloud
            self.cloud = sum(cv2.resize(rng.random((n * 9, n * 16), np.float32), (w, h), interpolation=cv2.INTER_CUBIC) / n
                             for n in (1, 2, 4)) / 1.75
        self.particles.step(dt, drag=2.5, lift=h * 0.03)
        shade = np.full_like(layer, 0.85)
        fade = min(1, max(0, (DURATION - t) / 2.2))
        grow = min(1, t / 0.5)
        for (x, y), tone in zip(self.particles.pos, self.shade):
            size = max(1, int(h * (0.03 + 0.11 * grow * tone)))
            cv2.circle(layer, (int(x), int(y)), size, 1.0, -1)
            cv2.circle(shade, (int(x), int(y)), size, float(tone), -1)
        layer = cv2.GaussianBlur(layer, (0, 0), h * 0.03)
        # As it fades, thin patches of the cloud clear first
        layer *= np.clip(self.cloud - 1 + 2 * fade, 0, 1)
        shade = cv2.GaussianBlur(shade, (0, 0), h * 0.035) * (0.6 + 0.5 * self.cloud)
        cover = _enlarge(layer, frame)[..., None] * 0.96
        tone = _enlarge(shade, frame)[..., None]
        return (frame * (1 - cover) + tone * 255 * cover).clip(0, 255).astype(np.uint8)


EFFECTS = {"fire": Fire, "lightning": Lightning, "smoke": Smoke}
