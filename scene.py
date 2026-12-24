"""What every jutsu shares: lighting the person and room, sparks, shake and flash."""
import moderngl
import numpy as np

from gpu import NOISE

# Lights the room and the person, then lays the effect behind and in front of them
COMBINE = """#version 330
in vec2 uv;
out vec4 colour;
uniform sampler2D camera, person, front, behind;
uniform float aspect, time, glow, dim, haze, smoke, shine;
uniform vec2 shake, source;
uniform vec3 light, flash;
""" + NOISE + """
vec3 blurred(vec2 at) {     // smaller copies of the effect, added up, make a soft halo
    return textureLod(front, at, 3.).rgb * .4 + textureLod(front, at, 4.5).rgb * .35 + textureLod(front, at, 6.).rgb * .25;
}
void main() {
    vec2 at = (uv - .5) * .975 + .5 + shake;     // zoomed in a little, so shaking never shows an edge
    vec3 halo = blurred(at);
    // Hot air bends the picture around flames
    float hot = min(1., dot(halo, vec3(.4)));
    vec2 bend = vec2(noise(vec3(at * 28. + vec2(0, time * 7.), time)), noise(vec3(at * 28. + 9. + vec2(0, time * 7.), time))) - .5;
    vec2 seen = at + bend * haze * hot;
    vec3 room = texture(camera, seen).bgr;
    float body = smoothstep(.25, .75, texture(person, seen).r);

    vec2 p = (at - .5) * vec2(aspect, 1);
    float far = distance(p, source);
    // The body is close to the effect, so it catches more light than the wall behind
    float lit = glow * mix(.3 / (1. + far * far * 1.5), .85 / (1. + far * far * 4.), body);
    // Edges of the body that face it catch the most
    vec2 px = vec2(.012 / aspect, .012);
    vec2 edge = vec2(texture(person, seen + vec2(px.x, 0)).r - texture(person, seen - vec2(px.x, 0)).r,
                     texture(person, seen + vec2(0, px.y)).r - texture(person, seen - vec2(0, px.y)).r);
    lit += glow * body * max(0., dot(-edge, normalize(source - p + 1e-4))) * .8;
    vec3 scene = room * (1. - dim * min(glow, 1.)) + room * light * lit;

    // Thin smoke in the room, then the effect's own layer, both hidden by the person
    float cloud = smoothstep(.35, .8, fbm(vec3(p * 3.2 + vec2(0, time * .55), time * .25)));
    vec3 smoke_colour = vec3(.2, .19, .185) + light * .35 * glow;
    scene = mix(scene, smoke_colour, cloud * smoke * (1. - body) * .75);
    vec4 back = texture(behind, at);
    scene = mix(scene, scene * (1. - back.a) + back.rgb, 1. - body);

    vec4 over = texture(front, at);
    vec3 behind_it = scene * (1. - over.a);
    vec3 bright = over.rgb + halo * .35;
    // Glowing effects bloom and burn out to white; smoke just covers what is behind it
    scene = mix(behind_it + over.rgb, behind_it + (1. - exp(-bright * 1.25)) * (1. - behind_it * .6), shine);
    scene += flash;
    colour = vec4(clamp(scene, 0., 1.).bgr, 1);
}
"""

# Glowing streaks and bolts: coloured triangles, added to what is already there
GLOW_VERTEX = """#version 330
in vec2 place;
in float heat;
out float brightness;
void main() { brightness = heat; gl_Position = vec4(place, 0, 1); }
"""
GLOW = """#version 330
in float brightness;
uniform vec3 tint;
out vec4 colour;
void main() { colour = vec4(tint * brightness, 0); }
"""


def ramp(start, end, t):
    """0 before start, 1 after end, smooth between."""
    x = min(1, max(0, (t - start) / (end - start)))
    return x * x * (3 - 2 * x)


class Effect:
    """Positions are in picture heights from the middle of the picture; y points down."""
    anchor = None   # which body part it follows: "mouth", "hand" or None

    def __init__(self, gpu, *shaders):
        self.gpu = gpu
        for shader in (COMBINE, *shaders):
            gpu.program(shader)
        gpu.program(GLOW, GLOW_VERTEX)
        self.last_t = 0
        self.at = None
        self.rng = np.random.default_rng()
        self.sparks = np.empty((0, 6))      # x, y, speed x, speed y, age, life

    def begin(self, frame, t, at):
        """Call first in every draw: works out the time step and smooths the tracked position."""
        self.height, self.width = frame.shape[:2]
        self.aspect = self.width / self.height
        self.dt, self.last_t = min(t - self.last_t, 0.1), t
        target = np.array([(at[0] / self.width - 0.5) * self.aspect, at[1] / self.height - 0.5])
        self.at = target if self.at is None else self.at + (target - self.at) * min(1, self.dt * 12)

    def layer(self, name):
        """A half-size picture to draw glowing or smoky things in."""
        layer = self.gpu.texture(name, self.width // 2, self.height // 2, 4, "f2")
        layer.filter = moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR
        return layer

    def shake(self, t, strength):
        return tuple(0.0035 * strength * np.array([np.sin(t * 61) + np.sin(t * 43), np.sin(t * 53 + 2) + np.sin(t * 71)]))

    def combine(self, frame, person, t, front, behind=None, *, glow, light, source, shake=(0, 0), flash=(0, 0, 0),
                dim=0.55, haze=0.0, smoke=0.0, shine=1.0):
        """Put the layers together with the camera picture, and return the finished picture."""
        gpu = self.gpu
        front.build_mipmaps()
        if behind is None:
            behind = gpu.upload("nothing", np.zeros((1, 1, 4), np.uint8))
        buffer = gpu.run(
            COMBINE, gpu.texture("picture", self.width, self.height, 3),
            {"camera": gpu.upload("camera", frame), "person": gpu.upload("person", person), "front": front,
             "behind": behind, "noise_tex": gpu.noise},
            aspect=self.aspect, time=t, glow=glow, light=light, source=tuple(source), shake=shake, flash=tuple(flash),
            dim=dim, haze=haze, smoke=smoke, shine=shine)
        # A copy, because OpenCV can't write text on read-only memory
        return np.frombuffer(buffer.read(components=3, alignment=1), np.uint8).reshape(frame.shape).copy()

    def add_lines(self, start, end, heat_start, heat_end, width, tint):
        """Add glowing lines to the layer being drawn. Every argument but tint has one entry per line."""
        if not len(start):
            return
        along = end - start
        side = np.stack([-along[:, 1], along[:, 0]], 1)
        side *= (width / np.maximum(np.linalg.norm(side, axis=1), 1e-6) / 2)[:, None]
        corners = np.stack([start - side, start + side, end - side, start + side, end - side, end + side], 1)
        heat = np.stack([heat_start, heat_start, heat_end, heat_start, heat_end, heat_end], 1)
        points = np.dstack([corners * (2 / self.aspect, 2), heat]).astype("f4")
        ctx, program = self.gpu.ctx, self.gpu.program(GLOW, GLOW_VERTEX)
        program["tint"] = tint
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ONE, moderngl.ONE
        ctx.simple_vertex_array(program, ctx.buffer(points.tobytes()), "place", "heat").render(moderngl.TRIANGLES)
        ctx.disable(moderngl.BLEND)

    def draw_sparks(self, rate, speed, spread, rise, tint):
        """Move the sparks, add new ones around the tracked point, and draw each as a short streak."""
        count, dt = self.rng.poisson(rate * self.dt), self.dt
        angle = self.rng.uniform(0, 2 * np.pi, count)
        way = np.stack([np.cos(angle), np.sin(angle)], 1)
        start = self.at + way * spread * self.rng.uniform(0.2, 1.3, (count, 1))
        self.sparks = np.vstack([self.sparks, np.column_stack([
            start, way * self.rng.uniform(*speed, (count, 1)), np.zeros(count), self.rng.uniform(0.4, 1.3, count)])])
        place, velocity = self.sparks[:, :2], self.sparks[:, 2:4]
        velocity *= 1 - min(1, 1.6 * dt)
        velocity += self.rng.normal(0, 3.5, velocity.shape) * dt
        velocity[:, 1] -= rise * dt
        place += velocity * dt
        self.sparks[:, 4] += dt
        self.sparks = self.sparks[self.sparks[:, 4] < self.sparks[:, 5]]
        place, velocity = self.sparks[:, :2], self.sparks[:, 2:4]
        heat = 1 - self.sparks[:, 4] / self.sparks[:, 5]
        self.add_lines(place, place - velocity * 0.022, heat, heat * 0.3, np.full(len(heat), 0.0028), tint)
