import warp as wp
import numpy as np
import pyglet

from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram

wp.init()


# ========================================
# CONFIGURATION
# ========================================

NUM_PARTICLES = 5000
TRAIL_LENGTH = 10

WIDTH = 900
HEIGHT = 900

INTERACTION_RADIUS = 0.18
REPULSION_STRENGTH = 30.0

DEVICE = "cuda:0"

mouse = wp.vec2(5.0, 5.0)
mouse_force = 0.0


# ========================================
# MAIN PHYSICS KERNEL
# ========================================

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

    # Organic flow field
    flow_x = wp.sin(p[1] * 1.5)
    flow_y = wp.cos(p[0] * 1.5)

    flow = wp.vec2(flow_x, flow_y)

    v = v + flow * 3.0 * dt

    # Mouse interaction
    direction = mouse - p
    distance = wp.length(direction)

    if distance > 0.01:

        direction = direction / distance

        attraction = (
            direction * force
            / (1.0 + distance)
        )

        tangent = wp.vec2(
            -direction[1],
            direction[0]
        )

        vortex = (
            tangent * force * 0.8
            / (1.0 + distance)
        )

        v = v + (attraction + vortex) * dt

    # Damping and movement
    v = v * 0.985
    p = p + v * dt

    # Left boundary
    if p[0] < 0.0:
        p[0] = 0.0
        v[0] = -v[0]

    # Right boundary
    if p[0] > 10.0:
        p[0] = 10.0
        v[0] = -v[0]

    # Bottom boundary
    if p[1] < 0.0:
        p[1] = 0.0
        v[1] = -v[1]

    # Top boundary
    if p[1] > 10.0:
        p[1] = 10.0
        v[1] = -v[1]

    positions[i] = p
    velocities[i] = v


# ========================================
# SPATIAL GRID PREPARATION
# ========================================

@wp.kernel
def prepare_grid_points(
    positions: wp.array(dtype=wp.vec2),
    grid_points: wp.array(dtype=wp.vec3)
):
    i = wp.tid()

    p = positions[i]

    grid_points[i] = wp.vec3(
        p[0],
        p[1],
        0.0
    )


# ========================================
# PARTICLE-TO-PARTICLE REPULSION
# ========================================

@wp.kernel
def apply_repulsion(
    grid: wp.handle,
    grid_points: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec2),
    radius: float,
    strength: float,
    dt: float
):
    i = wp.tid()

    p = grid_points[i]

    acceleration = wp.vec2(0.0, 0.0)

    # Query nearby spatial cells
    for j in wp.hash_grid_query(grid, p, radius):

        # Ignore the current particle
        if j != i:

            delta = p - grid_points[j]

            distance = wp.length(delta)

            # Process particles within radius
            if distance > 0.0001 and distance < radius:

                direction = delta / distance

                weight = 1.0 - distance / radius

                acceleration = acceleration + (
                    wp.vec2(
                        direction[0],
                        direction[1]
                    )
                    * weight
                    * strength
                )

    velocities[i] = (
        velocities[i] + acceleration * dt
    )


# ========================================
# PARTICLE INITIALIZATION
# ========================================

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


# ========================================
# SPATIAL HASH GRID
# ========================================

grid_points = wp.zeros(
    NUM_PARTICLES,
    dtype=wp.vec3,
    device=DEVICE
)

hash_grid = wp.HashGrid(
    dim_x=64,
    dim_y=64,
    dim_z=1,
    device=DEVICE
)


# ========================================
# OPENGL WINDOW
# ========================================

window = pyglet.window.Window(
    width=WIDTH,
    height=HEIGHT,
    caption="NVIDIA Warp | Spatial Hashing",
    resizable=False,
    vsync=True
)

glClearColor(0.015, 0.015, 0.015, 1.0)

glEnable(GL_PROGRAM_POINT_SIZE)
glEnable(GL_BLEND)

glBlendFunc(GL_SRC_ALPHA, GL_ONE)


# ========================================
# PARTICLE VERTEX SHADER
# ========================================

vertex_source = """
#version 330 core

in vec2 position;
in float speed;

out float particleSpeed;

void main()
{
    vec2 p = position / 5.0 - 1.0;

    gl_Position = vec4(p, 0.0, 1.0);

    particleSpeed = speed;

    gl_PointSize = 3.0 + min(speed * 0.5, 5.0);
}
"""


# ========================================
# PARTICLE FRAGMENT SHADER
# ========================================

fragment_source = """
#version 330 core

in float particleSpeed;

out vec4 fragColor;

void main()
{
    float d = length(gl_PointCoord - vec2(0.5));

    if (d > 0.5)
        discard;

    float t = clamp(
        particleSpeed / 10.0,
        0.0,
        1.0
    );

    vec3 cold = vec3(0.05, 0.25, 1.0);
    vec3 warm = vec3(1.0, 0.3, 0.05);

    vec3 color = mix(cold, warm, t);

    float glow = exp(-12.0 * d * d);

    fragColor = vec4(color, glow * 0.6);
}
"""


# Compile particle shaders
program = ShaderProgram(
    Shader(vertex_source, "vertex"),
    Shader(fragment_source, "fragment")
)


# ========================================
# PARTICLE VERTEX BUFFER
# ========================================

vertex_list = program.vertex_list(
    NUM_PARTICLES,
    GL_POINTS,
    position=(
        "f",
        initial_positions.flatten()
    ),
    speed=(
        "f",
        np.linalg.norm(
            initial_velocities,
            axis=1
        ).astype(np.float32)
    )
)


# ========================================
# TRAIL HISTORY BUFFERS
# ========================================

history = np.repeat(
    initial_positions[np.newaxis, :, :],
    TRAIL_LENGTH,
    axis=0
)

segments = np.zeros(
    (TRAIL_LENGTH - 1, NUM_PARTICLES, 2, 2),
    dtype=np.float32
)

trail_ages = np.linspace(
    0.0,
    1.0,
    TRAIL_LENGTH,
    dtype=np.float32
)

segment_ages = np.stack(
    [
        trail_ages[:-1],
        trail_ages[1:]
    ],
    axis=1
)

segment_ages = np.repeat(
    segment_ages[:, np.newaxis, :],
    NUM_PARTICLES,
    axis=1
).flatten()


# ========================================
# TRAIL VERTEX SHADER
# ========================================

trail_vertex_source = """
#version 330 core

in vec2 position;
in float age;

out float trailAge;

void main()
{
    vec2 p = position / 5.0 - 1.0;

    gl_Position = vec4(p, 0.0, 1.0);

    trailAge = age;
}
"""


# ========================================
# TRAIL FRAGMENT SHADER
# ========================================

trail_fragment_source = """
#version 330 core

in float trailAge;

out vec4 fragColor;

void main()
{
    vec3 oldColor = vec3(0.03, 0.1, 0.8);
    vec3 newColor = vec3(0.1, 0.9, 1.0);

    vec3 color = mix(
        oldColor,
        newColor,
        trailAge
    );

    float alpha = pow(trailAge, 2.0) * 0.2;

    fragColor = vec4(color, alpha);
}
"""


# Compile trail shaders
trail_program = ShaderProgram(
    Shader(trail_vertex_source, "vertex"),
    Shader(trail_fragment_source, "fragment")
)


# ========================================
# TRAIL VERTEX BUFFER
# ========================================

trail_vertices = trail_program.vertex_list(
    (TRAIL_LENGTH - 1) * NUM_PARTICLES * 2,
    GL_LINES,
    position=(
        "f",
        segments.flatten()
    ),
    age=(
        "f",
        segment_ages
    )
)


# ========================================
# FPS COUNTER
# ========================================

fps = pyglet.window.FPSDisplay(window)


# ========================================
# MOUSE COORDINATES
# ========================================

def update_mouse(x, y):
    global mouse

    mouse = wp.vec2(
        x / window.width * 10.0,
        y / window.height * 10.0
    )


# ========================================
# MOUSE CONTROLS
# ========================================

@window.event
def on_mouse_motion(x, y, dx, dy):
    update_mouse(x, y)


@window.event
def on_mouse_drag(
    x, y, dx, dy, buttons, modifiers
):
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


# ========================================
# SIMULATION UPDATE
# ========================================

def update(dt):

    dt = min(dt, 0.033)

    # 1. Prepare spatial coordinates

    wp.launch(
        kernel=prepare_grid_points,
        dim=NUM_PARTICLES,
        inputs=[
            positions,
            grid_points
        ],
        device=DEVICE
    )

    # 2. Rebuild spatial hash grid

    hash_grid.build(
        points=grid_points,
        radius=INTERACTION_RADIUS
    )

    # 3. Apply particle-to-particle forces

    wp.launch(
        kernel=apply_repulsion,
        dim=NUM_PARTICLES,
        inputs=[
            hash_grid.id,
            grid_points,
            velocities,
            INTERACTION_RADIUS,
            REPULSION_STRENGTH,
            dt
        ],
        device=DEVICE
    )

    # 4. Execute main physics simulation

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

    # 5. Retrieve particle data

    data = positions.numpy()
    velocity_data = velocities.numpy()

    speeds = np.linalg.norm(
        velocity_data,
        axis=1
    ).astype(np.float32)

    # 6. Update particle vertices

    vertex_list.position[:] = data.flatten()
    vertex_list.speed[:] = speeds

    # 7. Update position history

    history[:-1] = history[1:]
    history[-1] = data

    # 8. Generate trail geometry

    segments[:, :, 0, :] = history[:-1]
    segments[:, :, 1, :] = history[1:]

    # 9. Upload trail geometry to OpenGL

    trail_vertices.position[:] = segments.flatten()


# ========================================
# RENDERING
# ========================================

@window.event
def on_draw():

    window.clear()

    # Render particle trails
    trail_program.use()
    trail_vertices.draw(GL_LINES)
    trail_program.stop()

    # Render particle heads
    program.use()
    vertex_list.draw(GL_POINTS)
    program.stop()

    # Display FPS counter
    fps.draw()


# ========================================
# START APPLICATION
# ========================================

pyglet.clock.schedule_interval(
    update,
    1.0 / 60.0
)

pyglet.app.run()