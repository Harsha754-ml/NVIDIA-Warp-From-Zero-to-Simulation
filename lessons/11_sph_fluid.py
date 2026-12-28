import warp as wp
import numpy as np
import pyglet

from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram

wp.init()


# ==========================================
# CONFIGURATION
# ==========================================

WIDTH = 900
HEIGHT = 900

DEVICE = "cuda:0"

DOMAIN_SIZE = 10.0

PARTICLES_X = 40
PARTICLES_Y = 30

NUM_PARTICLES = PARTICLES_X * PARTICLES_Y

SPACING = 0.115
SMOOTHING_RADIUS = 0.24

REST_DENSITY = 1000.0
PARTICLE_MASS = REST_DENSITY * SPACING**2

PRESSURE_STIFFNESS = 60.0
VISCOSITY = 8.0

GRAVITY = -9.81

SUBSTEPS = 4

BOUNDARY_RADIUS = 0.06
BOUNCE = 0.25

mouse = wp.vec3(5.0, 5.0, 0.0)
mouse_force = 0.0


# ==========================================
# SPH KERNEL CONSTANTS
# ==========================================

H = SMOOTHING_RADIUS

POLY6 = 4.0 / (np.pi * H**8)

SPIKY_GRADIENT = -30.0 / (np.pi * H**5)


# ==========================================
# DENSITY AND PRESSURE KERNEL
# ==========================================

@wp.kernel
def compute_density_pressure(
    grid: wp.handle,
    positions: wp.array(dtype=wp.vec3),
    densities: wp.array(dtype=wp.float32),
    pressures: wp.array(dtype=wp.float32),
    radius: float,
    mass: float,
    rest_density: float,
    stiffness: float,
    poly6: float
):
    i = wp.tid()

    p = positions[i]

    density = float(0.0)

    radius_squared = radius * radius

    for j in wp.hash_grid_query(grid, p, radius):

        delta = p - positions[j]

        distance_squared = wp.dot(delta, delta)

        if distance_squared < radius_squared:

            q = radius_squared - distance_squared

            density = density + (
                mass * poly6 * q * q * q
            )

    density = wp.max(density, 1.0)

    densities[i] = density

    pressures[i] = wp.max(
        stiffness * (density - rest_density),
        0.0
    )


# ==========================================
# PRESSURE AND VISCOSITY FORCES
# ==========================================

@wp.kernel
def compute_forces(
    grid: wp.handle,
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    densities: wp.array(dtype=wp.float32),
    pressures: wp.array(dtype=wp.float32),
    accelerations: wp.array(dtype=wp.vec3),
    radius: float,
    mass: float,
    viscosity: float,
    gravity: float,
    poly6: float,
    spiky_gradient: float,
    mouse: wp.vec3,
    mouse_force: float
):
    i = wp.tid()

    p = positions[i]
    v = velocities[i]

    rho_i = densities[i]
    pressure_i = pressures[i]

    acceleration = wp.vec3(0.0, gravity, 0.0)

    # Search neighbouring particles
    for j in wp.hash_grid_query(grid, p, radius):

        if j != i:

            delta = p - positions[j]

            distance = wp.length(delta)

            if distance > 0.00001 and distance < radius:

                rho_j = densities[j]
                pressure_j = pressures[j]

                direction = delta / distance

                # --------------------------
                # Pressure acceleration
                # --------------------------

                q = radius - distance

                gradient = (
                    direction
                    * spiky_gradient
                    * q * q
                )

                pressure_acceleration = (
                    -mass
                    * (
                        pressure_i / (rho_i * rho_i)
                        + pressure_j / (rho_j * rho_j)
                    )
                    * gradient
                )

                acceleration = (
                    acceleration
                    + pressure_acceleration
                )

                # --------------------------
                # Velocity smoothing
                # --------------------------

                r2 = distance * distance

                h2 = radius * radius

                weight = h2 - r2

                kernel_weight = (
                    poly6
                    * weight
                    * weight
                    * weight
                )

                velocity_difference = (
                    velocities[j] - v
                )

                viscosity_acceleration = (
                    viscosity
                    * mass / rho_j
                    * kernel_weight
                    * velocity_difference
                )

                acceleration = (
                    acceleration
                    + viscosity_acceleration
                )

    # --------------------------
    # Mouse interaction
    # --------------------------

    mouse_delta = mouse - p

    mouse_distance = wp.length(mouse_delta)

    if mouse_distance > 0.001 and mouse_distance < 1.0:

        influence = 1.0 - mouse_distance

        acceleration = acceleration + (
            mouse_delta / mouse_distance
            * mouse_force
            * influence
        )

    accelerations[i] = acceleration


# ==========================================
# PARTICLE INTEGRATION
# ==========================================

@wp.kernel
def integrate(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    accelerations: wp.array(dtype=wp.vec3),
    dt: float,
    domain_size: float,
    boundary_radius: float,
    bounce: float
):
    i = wp.tid()

    p = positions[i]
    v = velocities[i]

    # Update velocity
    v = v + accelerations[i] * dt

    # Limit extreme velocities for stability
    speed = wp.length(v)

    if speed > 12.0:
        v = v / speed * 12.0

    # Update position
    p = p + v * dt

    # Left boundary
    if p[0] < boundary_radius:

        p[0] = boundary_radius
        v[0] = wp.abs(v[0]) * bounce

    # Right boundary
    if p[0] > domain_size - boundary_radius:

        p[0] = domain_size - boundary_radius
        v[0] = -wp.abs(v[0]) * bounce

    # Bottom boundary
    if p[1] < boundary_radius:

        p[1] = boundary_radius
        v[1] = wp.abs(v[1]) * bounce

    # Top boundary
    if p[1] > domain_size - boundary_radius:

        p[1] = domain_size - boundary_radius
        v[1] = -wp.abs(v[1]) * bounce

    # Keep simulation two-dimensional
    p[2] = 0.0
    v[2] = 0.0

    positions[i] = p
    velocities[i] = v


# ==========================================
# INITIAL FLUID PARTICLES
# ==========================================

initial_positions = []

for y in range(PARTICLES_Y):
    for x in range(PARTICLES_X):

        initial_positions.append([
            1.0 + x * SPACING,
            2.5 + y * SPACING,
            0.0
        ])

initial_positions = np.array(
    initial_positions,
    dtype=np.float32
)

positions = wp.array(
    initial_positions,
    dtype=wp.vec3,
    device=DEVICE
)

velocities = wp.zeros(
    NUM_PARTICLES,
    dtype=wp.vec3,
    device=DEVICE
)

accelerations = wp.zeros(
    NUM_PARTICLES,
    dtype=wp.vec3,
    device=DEVICE
)

densities = wp.zeros(
    NUM_PARTICLES,
    dtype=wp.float32,
    device=DEVICE
)

pressures = wp.zeros(
    NUM_PARTICLES,
    dtype=wp.float32,
    device=DEVICE
)


# ==========================================
# SPATIAL HASH GRID
# ==========================================

hash_grid = wp.HashGrid(
    dim_x=64,
    dim_y=64,
    dim_z=1,
    device=DEVICE
)


# ==========================================
# OPENGL WINDOW
# ==========================================

window = pyglet.window.Window(
    width=WIDTH,
    height=HEIGHT,
    caption="NVIDIA Warp | 2D SPH Fluid",
    resizable=False,
    vsync=True
)

glClearColor(0.015, 0.025, 0.045, 1.0)

glEnable(GL_PROGRAM_POINT_SIZE)
glEnable(GL_BLEND)

glBlendFunc(
    GL_SRC_ALPHA,
    GL_ONE_MINUS_SRC_ALPHA
)


# ==========================================
# VERTEX SHADER
# ==========================================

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

    gl_PointSize = 11.0;
}
"""


# ==========================================
# FRAGMENT SHADER
# ==========================================

fragment_source = """
#version 330 core

in float particleSpeed;

out vec4 fragColor;

void main()
{
    float distanceFromCenter =
        length(gl_PointCoord - vec2(0.5));

    if (distanceFromCenter > 0.5)
        discard;

    vec3 deepBlue = vec3(
        0.02, 0.25, 0.85
    );

    vec3 lightBlue = vec3(
        0.2, 0.85, 1.0
    );

    float t = clamp(
        particleSpeed / 8.0,
        0.0,
        1.0
    );

    vec3 color = mix(
        deepBlue,
        lightBlue,
        t
    );

    float alpha = 1.0 - smoothstep(
        0.35,
        0.5,
        distanceFromCenter
    );

    fragColor = vec4(color, alpha);
}
"""


# ==========================================
# COMPILE SHADERS
# ==========================================

program = ShaderProgram(
    Shader(vertex_source, "vertex"),
    Shader(fragment_source, "fragment")
)

vertex_list = program.vertex_list(
    NUM_PARTICLES,
    GL_POINTS,
    position=(
        "f",
        initial_positions[:, :2].flatten()
    ),
    speed=(
        "f",
        np.zeros(NUM_PARTICLES, dtype=np.float32)
    )
)

fps = pyglet.window.FPSDisplay(window)


# ==========================================
# MOUSE CONTROLS
# ==========================================

def update_mouse(x, y):
    global mouse

    mouse = wp.vec3(
        x / window.width * DOMAIN_SIZE,
        y / window.height * DOMAIN_SIZE,
        0.0
    )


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
        mouse_force = -65.0

    elif button == pyglet.window.mouse.RIGHT:
        mouse_force = 65.0


@window.event
def on_mouse_release(x, y, button, modifiers):
    global mouse_force

    mouse_force = 0.0


@window.event
def on_mouse_leave(x, y):
    global mouse_force

    mouse_force = 0.0


# ==========================================
# SIMULATION LOOP
# ==========================================

def update(dt):

    dt = min(dt, 1.0 / 60.0)

    sub_dt = dt / SUBSTEPS

    for _ in range(SUBSTEPS):

        # 1. Rebuild spatial hash grid

        hash_grid.build(
            points=positions,
            radius=SMOOTHING_RADIUS
        )

        # 2. Compute density and pressure

        wp.launch(
            kernel=compute_density_pressure,
            dim=NUM_PARTICLES,
            inputs=[
                hash_grid.id,
                positions,
                densities,
                pressures,
                SMOOTHING_RADIUS,
                PARTICLE_MASS,
                REST_DENSITY,
                PRESSURE_STIFFNESS,
                float(POLY6)
            ],
            device=DEVICE
        )

        # 3. Compute fluid forces

        wp.launch(
            kernel=compute_forces,
            dim=NUM_PARTICLES,
            inputs=[
                hash_grid.id,
                positions,
                velocities,
                densities,
                pressures,
                accelerations,
                SMOOTHING_RADIUS,
                PARTICLE_MASS,
                VISCOSITY,
                GRAVITY,
                float(POLY6),
                float(SPIKY_GRADIENT),
                mouse,
                mouse_force
            ],
            device=DEVICE
        )

        # 4. Integrate particle motion

        wp.launch(
            kernel=integrate,
            dim=NUM_PARTICLES,
            inputs=[
                positions,
                velocities,
                accelerations,
                sub_dt,
                DOMAIN_SIZE,
                BOUNDARY_RADIUS,
                BOUNCE
            ],
            device=DEVICE
        )

    # 5. Retrieve particle data for rendering

    position_data = positions.numpy()
    velocity_data = velocities.numpy()

    speeds = np.linalg.norm(
        velocity_data,
        axis=1
    ).astype(np.float32)

    vertex_list.position[:] = (
        position_data[:, :2].flatten()
    )

    vertex_list.speed[:] = speeds


# ==========================================
# RENDERING
# ==========================================

@window.event
def on_draw():

    window.clear()

    program.use()

    vertex_list.draw(GL_POINTS)

    program.stop()

    fps.draw()


# ==========================================
# APPLICATION ENTRY
# ==========================================

pyglet.clock.schedule_interval(
    update,
    1.0 / 60.0
)

pyglet.app.run()