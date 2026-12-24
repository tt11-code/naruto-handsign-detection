"""Great Fireball: a jet from the mouth that swells into a churning ball of fire."""
import numpy as np

from gpu import NOISE
from scene import Effect, ramp

IGNITE, BURNOUT = 0.5, 3.5      # seconds: embers gather, then fire, then smoke until DURATION
DURATION = 4.5

# Marches through a 3D cloud of fire. Units are picture heights; z points at the viewer.
FIRE = """#version 330
in vec2 uv;
out vec4 colour;
uniform float aspect, time, size, heat, fade, gather;
uniform vec2 mouth;
""" + NOISE + """
const vec3 EYE = vec3(0, 0, 2.4);

void main() {
    vec2 p = (uv - .5) * vec2(aspect, 1);
    vec3 from = vec3(mouth, 0);
    vec3 ray = normalize(vec3(p, 0) - EYE);
    vec3 light = vec3(0);
    float clear = 1.;

    if (size > 0. && fade > 0.) {
        // The ball leaves the mouth and comes at the viewer, drifting to the middle
        float z = min(size * 3.2, 1.);
        vec2 aim = mix(mouth, mouth * .55 + vec2(0, .1), z);
        vec3 ball = vec3(aim * (EYE.z - z) / EYE.z, z);
        vec3 axis = ball - from;
        float along = (EYE.z - 1.45) / -ray.z + .02 * noise(vec3(gl_FragCoord.xy, time * 60.));
        float far = (EYE.z + .12) / -ray.z;
        for (int i = 0; i < 72 && along < far && clear > .02; i++) {
            vec3 q = EYE + ray * along;
            float h = clamp(dot(q - from, axis) / dot(axis, axis), 0., 1.);
            float radius = mix(.018, size, h * h);
            float outside = distance(q, from + axis * h) - radius;
            if (outside > radius * .7 + .01) { along += max(.02, outside - radius * .6); continue; }
            // Noise carried towards the viewer and upwards, folded by a slower noise
            vec3 s = (q - ball) * 7.5 + vec3(0, time * 2.2, -time * 4.);
            s += (noise(s * .5 + time * .5) - .5) * 1.6;
            float n = fbm(s);
            float depth = -outside / radius + (n - .5) * 2.1;
            // Fading eats the cloud away from its thin parts first
            float density = smoothstep(0., .35, depth - (1. - fade) * 1.1) * fade;
            float step_size = .024;
            if (density > .001) {
                float temp = clamp(depth * .6 + .1 + (n - .5) * 1.7, 0., 1.) * heat;
                vec3 flame = mix(vec3(1.1, .1, .005), vec3(1.9, .62, .06), smoothstep(.1, .55, temp));
                flame = mix(flame, vec3(2.4, 1.5, .5), smoothstep(.65, 1., temp));
                flame *= temp * temp * 2.6 + temp * .5;
                vec3 soot = vec3(.05, .046, .044) * (1. + 5. * (1. - heat) * smoothstep(.3, .75, n) * (1.3 - q.y * 1.5)) + vec3(.25, .06, .01) * heat * .4;
                float block = 1. - exp(-density * step_size * 6. / (radius + .03));    // small jets burn denser
                light += clear * block * (flame + soot);
                clear *= 1. - block;
            }
            along += step_size;
        }
    }
    // Glow at the lips while the embers gather, and at the root of the jet
    float lips = length((p - mouth) * vec2(1, 1.5));
    light += vec3(1.5, .5, .1) * gather * (exp(-lips * lips * 2600.) * 1.6 + exp(-lips * 22.) * .3);
    colour = vec4(light, 1. - clear);
}
"""

class Fire(Effect):
    anchor = "mouth"
    duration = DURATION

    def __init__(self, gpu):
        super().__init__(gpu, FIRE)

    def draw(self, frame, t, at, person):
        self.begin(frame, t, at)
        burning = ramp(IGNITE, IGNITE + 0.12, t) * (1 - ramp(BURNOUT - 0.15, BURNOUT + 0.45, t))
        size = 0.0 if t < IGNITE else 0.03 + 0.28 * ramp(IGNITE - 0.3, IGNITE + 1.3, t) + 0.05 * ramp(BURNOUT, DURATION, t)
        gather = ramp(0, IGNITE, t) * (1 - ramp(BURNOUT - 0.3, BURNOUT, t))
        flicker = 1 + 0.07 * np.sin(t * 23) + 0.05 * np.sin(t * 37 + 1)
        rumble = burning * min(1, 0.3 + 2.5 * np.exp(-3 * max(0, t - IGNITE)))
        # One soft flash, rather than strobing, which can trigger seizures
        flash = 0.35 * ramp(IGNITE - 0.05, IGNITE + 0.08, t) * np.exp(-5 * max(0, t - IGNITE - 0.08))

        fire = self.layer("front")
        self.gpu.run(FIRE, fire, {"noise_tex": self.gpu.noise}, aspect=self.aspect, time=t, mouth=tuple(self.at),
                     size=size, heat=1 - ramp(BURNOUT - 0.1, BURNOUT + 0.45, t),
                     fade=1 - ramp(BURNOUT + 0.2, DURATION, t), gather=gather)
        self.draw_sparks(rate=0 if t > BURNOUT + 0.2 else 70 if t < IGNITE else 260,
                         speed=(0.1, 0.35) if t < IGNITE else (0.3, 1.3), spread=size, rise=0.5, tint=(3, 1.3, 0.35))
        return self.combine(
            frame, person, t, fire, glow=flicker * (0.18 * gather + burning * min(1, 0.45 + size * 2.4)),
            light=(1.5, 0.62, 0.2), source=self.at * 0.7 + (0, 0.07), shake=self.shake(t, rumble),
            flash=flash * np.array([1, 0.72, 0.4]), haze=0.009,
            smoke=ramp(IGNITE + 0.8, BURNOUT, t) * (1 - ramp(BURNOUT + 0.3, DURATION, t)))
