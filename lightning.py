"""Chidori: a crackling core around the hand that throws branching bolts."""
import numpy as np

from gpu import NOISE
from scene import Effect, ramp

IGNITE, FADE = 0.4, 3.4     # seconds: small arcs gather, then full power until FADE
DURATION = 4.0

CORE = """#version 330
in vec2 uv;
out vec4 colour;
uniform float aspect, time, power;
uniform vec2 hand;
""" + NOISE + """
void main() {
    vec2 p = (uv - .5) * vec2(aspect, 1) - hand;
    float r = length(p);
    vec2 way = p / max(r, 1e-4);
    // Noise read around a circle, so there is no seam
    float spikes = fbm(vec3(way * 3.5, time * 9.));
    float reach = .025 + .065 * power * (.35 + spikes * 1.3);
    float ball = exp(-pow(r / reach, 2.) * 2.2);
    // Thin filaments where a warped noise crosses its middle value
    vec2 s = p * 17. + (vec2(noise(vec3(p * 11., time * 5.)), noise(vec3(p * 11. + 7., time * 5.))) - .5) * 4.;
    float thread = 1. - smoothstep(0., .07, abs(noise(vec3(s, time * 6.)) - .5));
    float shell = exp(-pow(r / (.2 * power + .02), 2.) * 2.5);
    vec3 light = vec3(.75, 1.05, 1.5) * ball * 2.4 + vec3(.3, .7, 1.7) * thread * shell * 1.6 + vec3(.05, .2, .65) * shell * .8;
    colour = vec4(light * power, min(1., ball * 1.3) * power * .6);
}
"""


class Lightning(Effect):
    anchor = "hand"
    duration = DURATION

    def __init__(self, gpu):
        super().__init__(gpu, CORE)
        self.bolts = []     # each: when it struck, how long it lingers, and its lines relative to the hand

    def _strike(self, reach, t):
        """A new forked bolt, as rows of: x, y, end x, end y, brightness, end brightness."""
        lines = []

        def grow(start, angle, length, bright, depth):
            end = start + length * np.array([np.cos(angle), np.sin(angle)])
            points, jitter = np.array([start, end]), length * 0.17
            for _ in range(5 - depth):
                middle = (points[:-1] + points[1:]) / 2 + self.rng.normal(0, jitter * 0.6, (len(points) - 1, 2))
                points = np.insert(points, np.arange(1, len(points)), middle, axis=0)
                jitter /= 2
            level = bright * np.linspace(1, 0.35, len(points))
            lines.append(np.column_stack([points[:-1], points[1:], level[:-1], level[1:]]))
            if depth < 2:
                for i in self.rng.integers(2, len(points) - 1, self.rng.integers(1, 4)):
                    grow(points[i], angle + self.rng.choice([-1, 1]) * self.rng.uniform(0.3, 0.9),
                         length * self.rng.uniform(0.2, 0.45), bright * 0.5, depth + 1)

        grow(np.zeros(2), self.rng.uniform(0, 2 * np.pi), reach, 1.0, 0)
        self.bolts.append((t, self.rng.uniform(0.09, 0.28), np.vstack(lines)))

    def draw(self, frame, t, at, person):
        self.begin(frame, t, at)
        on = ramp(IGNITE - 0.05, IGNITE + 0.15, t) * (1 - ramp(FADE, DURATION - 0.1, t))
        power = max(on, 0.3 * ramp(0, IGNITE, t) * (t < FADE))

        front = self.layer("front")
        self.gpu.run(CORE, front, {"noise_tex": self.gpu.noise}, aspect=self.aspect, time=t, hand=tuple(self.at), power=power)
        for _ in range(self.rng.poisson((12 + 38 * on) * power * self.dt)):
            self._strike((0.12 + self.rng.uniform(0.05, 0.6) * on) * (1.6 if self.rng.random() < 0.12 else 1), t)
        self.bolts = [b for b in self.bolts if t - b[0] < b[1]]
        for struck, life, lines in self.bolts:
            left = 1 - (t - struck) / life
            # Bolts creep outwards slightly as they die, instead of freezing
            places = lines[:, :4] * (1.06 - 0.06 * left) + np.tile(self.at, 2)
            bright, dim = lines[:, 4] * left, lines[:, 5] * left
            self.add_lines(places[:, :2], places[:, 2:], bright, dim, 0.0022 + 0.004 * lines[:, 4], (2.2, 3.4, 5))
        self.draw_sparks(rate=170 * on, speed=(0.4, 1.6), spread=0.05, rise=-1.2, tint=(1.4, 2.4, 3.6))

        # The room's light only wavers gently: strong flicker over the whole picture can trigger seizures
        waver = 1 + 0.05 * np.sin(t * 19) + 0.04 * np.sin(t * 31 + 1)
        flash = 0.3 * ramp(IGNITE - 0.05, IGNITE + 0.08, t) * np.exp(-6 * max(0, t - IGNITE - 0.08))
        return self.combine(
            frame, person, t, front, glow=power * waver, light=(0.45, 0.95, 2.1), source=self.at, dim=0.68,
            shake=self.shake(t, on * (0.15 + 1.2 * np.exp(-4 * max(0, t - IGNITE)))), flash=flash * np.array([0.6, 0.8, 1]))
