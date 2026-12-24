"""Runs an effect's shaders on the graphics card, over the camera frame."""
import sys

import moderngl
import numpy as np

QUAD = """#version 330
in vec2 corner;
out vec2 uv;    // 0,0 is the top left of the picture
void main() { uv = corner * 0.5 + 0.5; gl_Position = vec4(corner, 0, 1); }
"""

NOISE = """
uniform sampler3D noise_tex;
float noise(vec3 p) {
    vec3 cell = floor(p), f = fract(p);
    return texture(noise_tex, (cell + f * f * (3. - 2. * f) + .5) / 32.).r;
}
float fbm(vec3 p) {
    return noise(p) * .5 + noise(p * 2.03 + 5.) * .26 + noise(p * 4.1 + 11.) * .15 + noise(p * 8.3 + 17.) * .09;
}
"""


def _puffs(size=48):
    """A repeating 3D block of round blobs, large to small: brightest at each blob's middle."""
    rng, total = np.random.default_rng(5), 0
    grid = np.stack(np.meshgrid(*[(np.arange(size) + 0.5) / size] * 3, indexing="ij"), -1).astype("f4")
    for cells, share in ((4, 0.6), (8, 0.28), (16, 0.12)):
        middles = rng.random((cells, cells, cells, 3), "f4")
        cell = (grid * cells).astype(int)
        nearest = np.full((size,) * 3, 9, "f4")
        for step in np.ndindex(3, 3, 3):
            near = cell + step - 1
            gap = near + middles[tuple(np.moveaxis(near % cells, -1, 0))] - grid * cells
            nearest = np.minimum(nearest, (gap ** 2).sum(-1))
        total = total + share * (1 - np.sqrt(nearest))
    return total.astype("f4")


class Gpu:
    def __init__(self):
        try:
            self.ctx = moderngl.create_standalone_context(require=330)
        except Exception as error:
            sys.exit(f"The effects need a graphics card with OpenGL 3.3. Try updating your graphics driver. ({error})")
        self.ctx.gc_mode = "auto"    # frees per-frame buffers; by default they pile up
        self._corners = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self._programs = {}
        self._textures = {}
        random = np.random.default_rng(3).random((32, 32, 32), "f4")
        self.noise = self.ctx.texture3d((32, 32, 32), 1, random.tobytes(), dtype="f4")
        self.noise.filter = moderngl.LINEAR, moderngl.LINEAR
        puffs = _puffs()
        self.puffs = self.ctx.texture3d(puffs.shape, 1, puffs.tobytes(), dtype="f4")
        self.puffs.filter = moderngl.LINEAR, moderngl.LINEAR

    def program(self, source, vertex=QUAD):
        """A shader, compiled only once, because compiling causes a stutter."""
        if source not in self._programs:
            self._programs[source] = self.ctx.program(vertex_shader=vertex, fragment_shader=source)
        return self._programs[source]

    def texture(self, name, width, height, channels, dtype="f1"):
        """A reusable texture; made again only if its size changes."""
        old = self._textures.get(name)
        if old is None or old.size != (width, height):
            old = self._textures[name] = self.ctx.texture((width, height), channels, dtype=dtype)
            old.repeat_x = old.repeat_y = False
        return old

    def upload(self, name, image):
        image = np.ascontiguousarray(image)
        channels = image.shape[2] if image.ndim == 3 else 1
        texture = self.texture(name, image.shape[1], image.shape[0], channels)
        texture.write(image, alignment=1)
        return texture

    def run(self, source, target, textures, /, **values):
        """Draw a shader into a texture and return the framebuffer, still active."""
        program = self.program(source)
        for unit, (name, texture) in enumerate(textures.items()):
            texture.use(unit)
            program[name] = unit
        for name, value in values.items():
            program[name] = value
        buffer = self.ctx.framebuffer([target])
        buffer.use()
        self.ctx.simple_vertex_array(program, self._corners, "corner").render(moderngl.TRIANGLE_STRIP)
        return buffer
