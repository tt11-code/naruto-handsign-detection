"""Summoning: thick smoke that bursts up from the floor, in front of and behind the person."""
import numpy as np

from gpu import NOISE
from scene import Effect, ramp

BURST, CLEAR = 0.3, 1.7     # seconds: dust stirs, then the burst, then it drifts away from CLEAR
DURATION = 4.0

# Marches through one slab of the cloud: nearer than the person (z > 0) or beyond them
SMOKE = """#version 330
in vec2 uv;
out vec4 colour;
uniform float aspect, time, size, thin, near, far;
uniform vec3 room;
uniform sampler3D puff_tex;
""" + NOISE + """
const vec3 EYE = vec3(0, 0, 2.4);
const vec3 SUN = vec3(-.45, -.8, .4);

float cloud(vec3 q) {
    // A dome sitting on the floor, covered in round puffs. Above 0 is inside the smoke
    vec3 c = (q - vec3(0, .62, 0)) / vec3(1.2, 1.05, .55);
    float inside = size - length(c);
    if (inside < -.45) return inside;
    vec3 s = q * .62 + vec3(0, time * .11 + size * .25, -size * .3);
    s += (noise(q * 2.2 + time * .3) - .5) * .09;
    float puffs = texture(puff_tex, s).r * .7 + texture(puff_tex, s * 2.7 + time * .03).r * .22
        + texture(puff_tex, s * 6.3 - time * .05).r * .08;
    return inside * .8 + (puffs - .55) * 1.25 - thin * .8;
}
void main() {
    vec3 ray = normalize(vec3((uv - .5) * vec2(aspect, 1), 0) - EYE);
    vec3 light = vec3(0);
    float clear = 1., step_size = .03;
    float along = (EYE.z - near) / -ray.z + step_size * fract(sin(dot(gl_FragCoord.xy, vec2(12.99, 78.23))) * 43758.5);
    float end = (EYE.z - far) / -ray.z;
    for (int i = 0; i < 40 && along < end && clear > .02; i++) {
        vec3 q = EYE + ray * along;
        float depth = cloud(q);
        if (depth > 0.) {
            // Sides of each puff that face the light are bright, creases between them dark
            float sun = clamp(.42 + (depth - cloud(q + SUN * .07)) * 2.6, 0., 1.);
            vec3 shade = mix(vec3(.24, .26, .32), vec3(1.05, 1.03, 1.), sun) * room;
            float block = 1. - exp(-min(depth * 5., 1.) * step_size * mix(38., 0., thin));
            light += clear * block * shade;
            clear *= 1. - block;
        }
        along += depth < -.25 ? step_size * 2. : step_size;
    }
    colour = vec4(light, 1. - clear);
}
"""


class Smoke(Effect):
    duration = DURATION

    def __init__(self, gpu):
        super().__init__(gpu, SMOKE)

    def draw(self, frame, t, at, person):
        self.begin(frame, t, at)
        # Slams outwards, then keeps creeping
        since = max(0, t - BURST)
        size = 0.12 * ramp(0, BURST, t) + 1.2 * (1 - np.exp(-5 * since)) + 0.05 * since
        # Smoke takes on the room's own light, so it isn't glowing white in a dim room
        room = frame[::16, ::16].mean((0, 1))[::-1] / 255
        room = tuple(np.clip(0.5 + room * 0.9, 0, 1.15))
        layers = []
        for name, near, far in (("front", 0.95, 0.05), ("behind", -0.02, -0.75)):
            layers.append(self.layer(name))
            self.gpu.run(SMOKE, layers[-1], {"noise_tex": self.gpu.noise, "puff_tex": self.gpu.puffs}, aspect=self.aspect, time=t, size=size,
                         # The front clears first, so the person appears out of the smoke
                         thin=ramp(CLEAR, DURATION - (0.5 if name == "front" else 0.1), t), near=near, far=far, room=room)
        layers[1].build_mipmaps()
        flash = 0.3 * ramp(BURST - 0.05, BURST + 0.08, t) * np.exp(-6 * max(0, t - BURST - 0.08))
        return self.combine(
            frame, person, t, layers[0], layers[1], glow=0.35 * ramp(0, BURST, t) * (1 - ramp(CLEAR, DURATION, t)),
            shine=0.0, light=(0.5, 0.5, 0.52), source=(0, 0.4), flash=flash * np.ones(3),
            shake=self.shake(t, 0.4 * ramp(0, BURST, t) * (t < BURST) + 1.8 * (t >= BURST) * np.exp(-3.5 * since)))
