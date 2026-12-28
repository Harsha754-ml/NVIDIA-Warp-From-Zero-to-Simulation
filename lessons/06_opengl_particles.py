import warp as wp
import numpy as np
import pyglet

from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram

wp.init()

# ==========================
# Configuration
# ==========================

NUM_PARTICLES = 50000
WIDTH = 900
HEIGHT = 900
DEVICE = "cuda:0"

mouse = wp.vec2(5.0, 5.0)
mouse_force = 0.0


# ==========================
# GPU physics kernel
# ==========================

@wp.kernel
def simulate(
    positions: wp.array(dtype=wp.vec2),
    velocities: wp.array(dtype=wp.vec2),
    mouse: wp.vec2,
    force: float,
    dt: float
):
    i = wp.tid()

    p = positions[i]
    v = velocities[i]

    direction = mouse - p
    distance = wp.length(direction)

    if distance > 0.01:
        v = v + (
            direction / distance
            * force
            / (1.0 + distance)
        ) * dt

    v = v * 0.995
    p = p + v * dt

    if p[0] < 0.0:
        p[0] = 0.0
        v[0] = -v[0]

    if p[0] > 10.0:
        p[0] = 10.0
        v[0] = -v[0]

    if p[1] < 0.0:
        p[1] = 0.0
        v[1] = -v[1]

    if p[1] > 10.0:
        p[1] = 10.0
        v[1] = -v[1]

    positions[i] = p
    velocities[i] = v


# ==========================
# Create particles
# ==========================

rng = np.random.default_rng(42)

initial_positions = rng.uniform(
    0, 10, (NUM_PARTICLES, 2)
).astype(np.float32)

initial_velocities = rng.uniform(
    -1, 1, (NUM_PARTICLES, 2)
).astype(np.float32)

positions = wp.array(
    initial_positions,
    dtype=wp.vec2,
    device=DEVICE
)

velocities = wp.array(
    initial_velocities,
    dtype=wp.vec2,
    device=DEVICE
)


# ==========================
# OpenGL window
# ==========================

window = pyglet.window.Window(
    width=WIDTH,
    height=HEIGHT,
    caption="NVIDIA Warp | 50,000 Particles",
    resizable=False,
    vsync=True
)

glClearColor(0.015, 0.015, 0.015, 1.0)
glEnable(GL_PROGRAM_POINT_SIZE)
glEnable(GL_BLEND)
glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)


# ==========================
# Vertex shader
# ==========================

vertex_source = """
#version 330 core

in vec2 position;

void main()
{
    vec2 p = position / 5.0 - 1.0;

    gl_Position = vec4(p, 0.0, 1.0);

    gl_PointSize = 2.5;
}
"""


# ==========================
# Fragment shader
# ==========================

fragment_source = """
#version 330 core

out vec4 fragColor;

void main()
{
    float d = length(gl_PointCoord - vec2(0.5));

    if (d > 0.5)
        discard;

    float alpha = 1.0 - smoothstep(0.25, 0.5, d);

    fragColor = vec4(0.45, 0.92, 0.25, alpha);
}
"""


# Compile shaders
program = ShaderProgram(
    Shader(vertex_source, "vertex"),
    Shader(fragment_source, "fragment")
)


# Create vertex buffer
vertex_list = program.vertex_list(
    NUM_PARTICLES,
    GL_POINTS,
    position=("f", initial_positions.flatten())
)

fps = pyglet.window.FPSDisplay(window)


# ==========================
# Mouse controls
# ==========================

def update_mouse(x, y):
    global mouse

    mouse = wp.vec2(
        x / window.width * 10.0,
        y / window.height * 10.0
    )


@window.event
def on_mouse_motion(x, y, dx, dy):
    update_mouse(x, y)


@window.event
def on_mouse_drag(x, y, dx, dy, buttons, modifiers):
    update_mouse(x, y)


@window.event
def on_mouse_press(x, y, button, modifiers):
    global mouse_force

    update_mouse(x, y)

    if button == pyglet.window.mouse.LEFT:
        mouse_force = 50.0

    elif button == pyglet.window.mouse.RIGHT:
        mouse_force = -50.0


@window.event
def on_mouse_release(x, y, button, modifiers):
    global mouse_force
    mouse_force = 0.0


@window.event
def on_mouse_leave(x, y):
    global mouse_force
    mouse_force = 0.0


# ==========================
# Simulation update
# ==========================

def update(dt):

    dt = min(dt, 0.033)

    wp.launch(
        kernel=simulate,
        dim=NUM_PARTICLES,
        inputs=[
            positions,
            velocities,
            mouse,
            mouse_force,
            dt
        ],
        device=DEVICE
    )

    data = positions.numpy()

    vertex_list.position[:] = data.flatten()


# ==========================
# Render particles
# ==========================

@window.event
def on_draw():

    window.clear()

    program.use()
    vertex_list.draw(GL_POINTS)
    program.stop()

    fps.draw()


pyglet.clock.schedule_interval(update, 1.0 / 60.0)

pyglet.app.run()