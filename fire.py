"""Great Fireball: a jet from the mouth that swells into a churning ball of fire."""
import moderngl
import numpy as np

from gpu import NOISE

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

# Lights the room and the person, then lays the fire over them
COMBINE = """#version 330
in vec2 uv;
out vec4 colour;
uniform sampler2D camera, person, fire;
uniform float aspect, time, glow, flash, smoke;
uniform vec2 shake, source;
""" + NOISE + """
vec3 blurred(vec2 at) {     // smaller copies of the fire, added up, make a soft halo
    return textureLod(fire, at, 3.).rgb * .4 + textureLod(fire, at, 4.5).rgb * .35 + textureLod(fire, at, 6.).rgb * .25;
}
void main() {
    vec2 at = (uv - .5) * .975 + .5 + shake;     // zoomed in a little, so shaking never shows an edge
    vec3 halo = blurred(at);
    // Hot air bends the picture around the flames
    float hot = min(1., dot(halo, vec3(.4)));
    vec2 haze = vec2(noise(vec3(at * 28. + vec2(0, time * 7.), time)), noise(vec3(at * 28. + 9. + vec2(0, time * 7.), time))) - .5;
    vec2 seen = at + haze * .009 * hot;
    vec3 room = texture(camera, seen).bgr;
    float body = smoothstep(.25, .75, texture(person, seen).r);

    vec2 p = (at - .5) * vec2(aspect, 1);
    float far = distance(p, source);
    // The body is close to the fire, so it catches more light than the wall behind
    float lit = glow * mix(.3 / (1. + far * far * 1.5), .85 / (1. + far * far * 4.), body);
    // Edges of the body that face the fire catch the most
    vec2 px = vec2(.012 / aspect, .012);
    vec2 edge = vec2(texture(person, seen + vec2(px.x, 0)).r - texture(person, seen - vec2(px.x, 0)).r,
                     texture(person, seen + vec2(0, px.y)).r - texture(person, seen - vec2(0, px.y)).r);
    lit += glow * body * max(0., dot(-edge, normalize(source - p + 1e-4))) * .8;
    vec3 scene = room * (1. - .55 * min(glow, 1.)) + room * vec3(1.5, .62, .2) * lit;

    // Smoke gathers behind the person
    float cloud = smoothstep(.35, .8, fbm(vec3(p * 3.2 + vec2(0, time * .55), time * .25)));
    vec3 smoke_colour = vec3(.2, .19, .185) + vec3(.55, .2, .05) * glow;
    scene = mix(scene, smoke_colour, cloud * smoke * (1. - body) * .75);

    vec4 flames = texture(fire, at);
    vec3 bright = flames.rgb + halo * .35;
    scene = scene * (1. - flames.a) + (1. - exp(-bright * 1.25)) * (1. - scene * (1. - flames.a) * .6);
    scene += vec3(1., .72, .4) * flash;
    colour = vec4(clamp(scene, 0., 1.).bgr, 1);
}
"""

SPARK_VERTEX = """#version 330
in vec2 place;
in float heat;
out float brightness;
void main() { brightness = heat; gl_Position = vec4(place, 0, 1); }
"""
SPARK = """#version 330
in float brightness;
out vec4 colour;
void main() { colour = vec4(vec3(3., 1.3, .35) * brightness, 0); }
"""


def ramp(start, end, t):
    """0 before start, 1 after end, smooth between."""
    x = min(1, max(0, (t - start) / (end - start)))
    return x * x * (3 - 2 * x)


class Fire:
    anchor = "mouth"
    duration = DURATION

    def __init__(self, gpu):
        self.gpu = gpu
        gpu.program(FIRE)
        gpu.program(COMBINE)
        self.spark_program = gpu.program(SPARK, SPARK_VERTEX)
        self.last_t = 0
        self.mouth = None
        self.rng = np.random.default_rng()
        self.sparks = np.empty((0, 6), "f4")    # x, y, speed x, speed y, age, life

    def draw(self, frame, t, at, person):
        gpu, (h, w) = self.gpu, frame.shape[:2]
        dt, self.last_t = min(t - self.last_t, 0.1), t
        aspect = w / h
        target = np.array([(at[0] / w - 0.5) * aspect, at[1] / h - 0.5])
        # Smoothed, so the fire doesn't jitter with the face tracking
        self.mouth = target if self.mouth is None else self.mouth + (target - self.mouth) * min(1, dt * 12)

        burning = ramp(IGNITE, IGNITE + 0.12, t) * (1 - ramp(BURNOUT - 0.15, BURNOUT + 0.45, t))
        size = 0.0 if t < IGNITE else 0.03 + 0.28 * ramp(IGNITE - 0.3, IGNITE + 1.3, t) + 0.05 * ramp(BURNOUT, DURATION, t)
        gather = ramp(0, IGNITE, t) * (1 - ramp(BURNOUT - 0.3, BURNOUT, t))
        flicker = 1 + 0.07 * np.sin(t * 23) + 0.05 * np.sin(t * 37 + 1)
        glow = flicker * (0.18 * gather + burning * min(1, 0.45 + size * 2.4))
        rumble = burning * min(1, 0.3 + 2.5 * np.exp(-3 * max(0, t - IGNITE)))
        shake = 0.0035 * rumble * np.array([np.sin(t * 61) + np.sin(t * 43), np.sin(t * 53 + 2) + np.sin(t * 71)])

        half = gpu.texture("fire", w // 2, h // 2, 4, "f2")
        half.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
        gpu.run(FIRE, half, {"noise_tex": gpu.noise}, aspect=aspect, time=t, mouth=tuple(self.mouth), size=size,
                heat=1 - ramp(BURNOUT - 0.1, BURNOUT + 0.45, t), fade=1 - ramp(BURNOUT + 0.2, DURATION, t), gather=gather)
        self._draw_sparks(t, dt, aspect, size)
        half.build_mipmaps()

        buffer = gpu.run(
            COMBINE, gpu.texture("picture", w, h, 3),
            {"camera": gpu.upload("camera", frame), "person": gpu.upload("person", person), "fire": half,
             "noise_tex": gpu.noise},
            aspect=aspect, time=t, glow=glow, shake=tuple(shake), source=tuple(self.mouth * 0.7 + (0, 0.07)),
            # One soft flash, rather than strobing, which can trigger seizures
            flash=0.35 * ramp(IGNITE - 0.05, IGNITE + 0.08, t) * np.exp(-5 * max(0, t - IGNITE - 0.08)),
            smoke=ramp(IGNITE + 0.8, BURNOUT, t) * (1 - ramp(BURNOUT + 0.3, DURATION, t)))
        # A copy, because OpenCV can't write text on read-only memory
        return np.frombuffer(buffer.read(components=3, alignment=1), np.uint8).reshape(h, w, 3).copy()

    def _draw_sparks(self, t, dt, aspect, size):
        """Move the sparks and draw each as a short streak over the fire."""
        rate = 0 if t > BURNOUT + 0.2 else 70 if t < IGNITE else 260
        count = self.rng.poisson(rate * dt)
        angle = self.rng.uniform(0, 2 * np.pi, count)
        way = np.stack([np.cos(angle), np.sin(angle)], 1)
        speed = self.rng.uniform(0.1, 0.35, (count, 1)) if t < IGNITE else self.rng.uniform(0.3, 1.3, (count, 1))
        start = self.mouth + way * size * self.rng.uniform(0.2, 1.3, (count, 1))
        life = self.rng.uniform(0.4, 1.3, count)
        self.sparks = np.vstack([self.sparks, np.column_stack([start, way * speed, np.zeros(count), life])])
        place, speed, age, life = self.sparks[:, :2], self.sparks[:, 2:4], self.sparks[:, 4], self.sparks[:, 5]
        speed *= 1 - min(1, 1.6 * dt)
        speed += self.rng.normal(0, 3.5, speed.shape) * dt
        speed[:, 1] -= 0.5 * dt     # rise
        place += speed * dt
        age += dt
        self.sparks = self.sparks[age < life]
        if not len(self.sparks):
            return
        place, speed = self.sparks[:, :2], self.sparks[:, 2:4]
        heat = 1 - self.sparks[:, 4] / self.sparks[:, 5]
        ends = np.stack([place, place - speed * 0.022], 1) * (2 / aspect, 2)
        points = np.dstack([ends, np.stack([heat, heat * 0.3], 1)]).astype("f4")
        ctx = self.gpu.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        ctx.simple_vertex_array(self.spark_program, ctx.buffer(points.tobytes()), "place", "heat").render(moderngl.LINES)
        ctx.disable(moderngl.BLEND)
