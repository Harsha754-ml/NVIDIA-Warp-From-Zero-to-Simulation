import warp as wp
import numpy as np
import pyglet

from ctypes import byref
from pyglet.gl import *
from pyglet.graphics.shader import Shader, ShaderProgram

wp.init()


# ==========================================
# CONFIGURATION
# ==========================================

WIDTH = 900
HEIGHT = 900
DEVICE = "cuda:0"

DOMAIN = 10.0

NX = 40
NY = 30
N = NX * NY

SPACING = 0.115
H = 0.24

REST_DENSITY = 1000.0
MASS = REST_DENSITY * SPACING**2

STIFFNESS = 60.0
VISCOSITY = 8.0
GRAVITY = -9.81

SUBSTEPS = 4

POLY6 = float(4.0 / (np.pi * H**8))
SPIKY = float(-30.0 / (np.pi * H**5))

mouse = wp.vec3(5.0, 5.0, 0.0)
mouse_force = 0.0

paused = False


# ==========================================
# SPH DENSITY AND PRESSURE
# ==========================================

@wp.kernel
def density_pressure(
    grid: wp.handle,
    positions: wp.array(dtype=wp.vec3),
    density: wp.array(dtype=wp.float32),
    pressure: wp.array(dtype=wp.float32),
    h: float,
    mass: float,
    rest_density: float,
    stiffness: float,
    poly6: float
):
    i = wp.tid()

    p = positions[i]
    rho = float(0.0)

    for j in wp.hash_grid_query(grid, p, h):

        delta = p - positions[j]
        r2 = wp.dot(delta, delta)

        if r2 < h * h:

            q = h * h - r2

            rho = rho + mass * poly6 * q * q * q

    rho = wp.max(rho, 1.0)

    density[i] = rho

    pressure[i] = wp.max(
        stiffness * (rho - rest_density),
        0.0
    )


# ==========================================
# FLUID FORCES
# ==========================================

@wp.kernel
def fluid_forces(
    grid: wp.handle,
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    density: wp.array(dtype=wp.float32),
    pressure: wp.array(dtype=wp.float32),
    acceleration: wp.array(dtype=wp.vec3),
    h: float,
    mass: float,
    viscosity: float,
    gravity: float,
    poly6: float,
    spiky: float,
    mouse: wp.vec3,
    mouse_force: float
):
    i = wp.tid()

    p = positions[i]
    v = velocities[i]

    rho_i = density[i]
    pressure_i = pressure[i]

    a = wp.vec3(0.0, gravity, 0.0)

    for j in wp.hash_grid_query(grid, p, h):

        if j != i:

            delta = p - positions[j]
            r = wp.length(delta)

            if r > 0.00001 and r < h:

                rho_j = density[j]
                pressure_j = pressure[j]

                direction = delta / r

                q = h - r

                gradient = direction * spiky * q * q

                # Pressure acceleration

                a = a - (
                    mass
                    * (
                        pressure_i / (rho_i * rho_i)
                        + pressure_j / (rho_j * rho_j)
                    )
                    * gradient
                )

                # Velocity smoothing

                w = h * h - r * r

                weight = poly6 * w * w * w

                a = a + (
                    viscosity
                    * mass / rho_j
                    * weight
                    * (velocities[j] - v)
                )

    # Mouse force

    delta_mouse = mouse - p

    r_mouse = wp.length(delta_mouse)

    if r_mouse > 0.001 and r_mouse < 1.0:

        a = a + (
            delta_mouse / r_mouse
            * mouse_force
            * (1.0 - r_mouse)
        )

    acceleration[i] = a


# ==========================================
# TIME INTEGRATION
# ==========================================

@wp.kernel
def integrate(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    acceleration: wp.array(dtype=wp.vec3),
    dt: float
):
    i = wp.tid()

    v = velocities[i] + acceleration[i] * dt

    speed = wp.length(v)

    if speed > 12.0:
        v = v / speed * 12.0

    p = positions[i] + v * dt

    # Boundary collisions

    if p[0] < 0.06:

        p[0] = 0.06
        v[0] = wp.abs(v[0]) * 0.25

    if p[0] > 9.94:

        p[0] = 9.94
        v[0] = -wp.abs(v[0]) * 0.25

    if p[1] < 0.06:

        p[1] = 0.06
        v[1] = wp.abs(v[1]) * 0.25

    if p[1] > 9.94:

        p[1] = 9.94
        v[1] = -wp.abs(v[1]) * 0.25

    p[2] = 0.0
    v[2] = 0.0

    positions[i] = p
    velocities[i] = v


# ==========================================
# INITIALIZE PARTICLES
# ==========================================

initial = np.array(
    [
        [
            1.0 + x * SPACING,
            2.5 + y * SPACING,
            0.0
        ]
        for y in range(NY)
        for x in range(NX)
    ],
    dtype=np.float32
)

positions = wp.array(
    initial,
    dtype=wp.vec3,
    device=DEVICE
)

velocities = wp.zeros(
    N, dtype=wp.vec3, device=DEVICE
)

acceleration = wp.zeros(
    N, dtype=wp.vec3, device=DEVICE
)

density = wp.zeros(
    N, dtype=wp.float32, device=DEVICE
)

pressure = wp.zeros(
    N, dtype=wp.float32, device=DEVICE
)

grid = wp.HashGrid(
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
    caption="NVIDIA Warp | Metaball Fluid",
    vsync=True,
    resizable=False
)

glEnable(GL_PROGRAM_POINT_SIZE)


# ==========================================
# DENSITY FIELD TEXTURE
# ==========================================

texture = GLuint()

glGenTextures(1, byref(texture))

glBindTexture(GL_TEXTURE_2D, texture)

glTexImage2D(
    GL_TEXTURE_2D,
    0,
    GL_R16F,
    WIDTH,
    HEIGHT,
    0,
    GL_RED,
    GL_FLOAT,
    None
)

glTexParameteri(
    GL_TEXTURE_2D,
    GL_TEXTURE_MIN_FILTER,
    GL_LINEAR
)

glTexParameteri(
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_LINEAR
)

glTexParameteri(
    GL_TEXTURE_2D,
    GL_TEXTURE_WRAP_S,
    GL_CLAMP_TO_EDGE
)

glTexParameteri(
    GL_TEXTURE_2D,
    GL_TEXTURE_WRAP_T,
    GL_CLAMP_TO_EDGE
)


# ==========================================
# FRAMEBUFFER
# ==========================================

fbo = GLuint()

glGenFramebuffers(1, byref(fbo))

glBindFramebuffer(GL_FRAMEBUFFER, fbo)

glFramebufferTexture2D(
    GL_FRAMEBUFFER,
    GL_COLOR_ATTACHMENT0,
    GL_TEXTURE_2D,
    texture,
    0
)

status = glCheckFramebufferStatus(
    GL_FRAMEBUFFER
)

if status != GL_FRAMEBUFFER_COMPLETE:

    raise RuntimeError(
        f"Framebuffer incomplete: {status}"
    )

glBindFramebuffer(GL_FRAMEBUFFER, 0)

glBindTexture(GL_TEXTURE_2D, 0)


# ==========================================
# PASS 1: PARTICLE DENSITY SHADER
# ==========================================

density_vertex = """
#version 330 core

in vec2 position;

void main()
{
    vec2 p = position / 5.0 - 1.0;

    gl_Position = vec4(p, 0.0, 1.0);

    gl_PointSize = 32.0;
}
"""

density_fragment = """
#version 330 core

out vec4 fragColor;

void main()
{
    vec2 p = gl_PointCoord * 2.0 - 1.0;

    float r2 = dot(p, p);

    if (r2 >= 1.0)
        discard;

    float weight = 1.0 - r2;

    weight *= weight;

    fragColor = vec4(
        weight,
        0.0,
        0.0,
        1.0
    );
}
"""

density_program = ShaderProgram(
    Shader(density_vertex, "vertex"),
    Shader(density_fragment, "fragment")
)

particle_vertices = density_program.vertex_list(
    N,
    GL_POINTS,
    position=(
        "f",
        initial[:, :2].flatten()
    )
)


# ==========================================
# PASS 2: LIQUID SURFACE SHADER
# ==========================================

surface_vertex = """
#version 330 core

in vec2 position;

out vec2 uv;

void main()
{
    uv = position * 0.5 + 0.5;

    gl_Position = vec4(position, 0.0, 1.0);
}
"""

surface_fragment = """
#version 330 core

in vec2 uv;

uniform sampler2D density_tex;

out vec4 fragColor;

void main()
{
    // Read the particle density field

    float d = texture(density_tex, uv).r;

    // Get texture pixel size

    vec2 pixel = 1.0 /
        vec2(textureSize(density_tex, 0));

    // Sample neighbouring pixels

    float leftDensity =
        texture(
            density_tex,
            uv - vec2(pixel.x, 0.0)
        ).r;

    float rightDensity =
        texture(
            density_tex,
            uv + vec2(pixel.x, 0.0)
        ).r;

    float bottomDensity =
        texture(
            density_tex,
            uv - vec2(0.0, pixel.y)
        ).r;

    float topDensity =
        texture(
            density_tex,
            uv + vec2(0.0, pixel.y)
        ).r;

    // Estimate surface normal

    vec2 gradient = vec2(
        rightDensity - leftDensity,
        topDensity - bottomDensity
    );

    vec3 normal = normalize(
        vec3(-gradient * 18.0, 1.0)
    );

    vec3 light = normalize(
        vec3(-0.4, 0.8, 1.0)
    );

    float diffuse = max(
        dot(normal, light),
        0.0
    );

    // Reconstruct fluid surface

    float mask = smoothstep(
        0.45,
        0.60,
        d
    );

    float depth = clamp(
        d / 3.0,
        0.0,
        1.0
    );

    vec3 shallow = vec3(
        0.04,
        0.65,
        0.95
    );

    vec3 deep = vec3(
        0.02,
        0.16,
        0.48
    );

    vec3 water = mix(
        shallow,
        deep,
        depth
    );

    water *= 0.45 + diffuse * 0.85;

    // Bright edge highlights

    float edge = mask * (
        1.0 - smoothstep(
            0.60,
            1.15,
            d
        )
    );

    water += vec3(
        0.15,
        0.45,
        0.55
    ) * edge;

    // Background

    vec3 background = vec3(
        0.012,
        0.020,
        0.035
    );

    fragColor = vec4(
        mix(background, water, mask),
        1.0
    );
}
"""

surface_program = ShaderProgram(
    Shader(surface_vertex, "vertex"),
    Shader(surface_fragment, "fragment")
)


# ==========================================
# FULLSCREEN QUAD
# ==========================================

screen_quad = surface_program.vertex_list(
    6,
    GL_TRIANGLES,
    position=(
        "f",
        (
            -1.0, -1.0,
             1.0, -1.0,
             1.0,  1.0,

            -1.0, -1.0,
             1.0,  1.0,
            -1.0,  1.0
        )
    )
)

fps = pyglet.window.FPSDisplay(window)


# ==========================================
# MOUSE CONTROLS
# ==========================================

def update_mouse(x, y):

    global mouse

    mouse = wp.vec3(
        x / window.width * DOMAIN,
        y / window.height * DOMAIN,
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
# KEYBOARD CONTROLS
# ==========================================

@window.event
def on_key_press(symbol, modifiers):

    global paused, positions, velocities

    if symbol == pyglet.window.key.SPACE:

        paused = not paused

    elif symbol == pyglet.window.key.R:

        positions = wp.array(
            initial,
            dtype=wp.vec3,
            device=DEVICE
        )

        velocities = wp.zeros(
            N,
            dtype=wp.vec3,
            device=DEVICE
        )

        particle_vertices.position[:] = (
            initial[:, :2].flatten()
        )

    elif symbol == pyglet.window.key.ESCAPE:

        window.close()


# ==========================================
# SIMULATION LOOP
# ==========================================

def update(dt):

    if paused:
        return

    dt = min(dt, 1.0 / 60.0)

    sub_dt = dt / SUBSTEPS

    for _ in range(SUBSTEPS):

        # Rebuild neighbour grid

        grid.build(
            points=positions,
            radius=H
        )

        # Calculate density and pressure

        wp.launch(
            kernel=density_pressure,
            dim=N,
            inputs=[
                grid.id,
                positions,
                density,
                pressure,
                H,
                MASS,
                REST_DENSITY,
                STIFFNESS,
                POLY6
            ],
            device=DEVICE
        )

        # Calculate forces

        wp.launch(
            kernel=fluid_forces,
            dim=N,
            inputs=[
                grid.id,
                positions,
                velocities,
                density,
                pressure,
                acceleration,
                H,
                MASS,
                VISCOSITY,
                GRAVITY,
                POLY6,
                SPIKY,
                mouse,
                mouse_force
            ],
            device=DEVICE
        )

        # Integrate movement

        wp.launch(
            kernel=integrate,
            dim=N,
            inputs=[
                positions,
                velocities,
                acceleration,
                sub_dt
            ],
            device=DEVICE
        )

    # Upload particle positions

    data = positions.numpy()

    particle_vertices.position[:] = (
        data[:, :2].flatten()
    )


# ==========================================
# TWO-PASS FLUID RENDERING
# ==========================================

@window.event
def on_draw():

    # --------------------------------------
    # PASS 1: Render density into texture
    # --------------------------------------

    glBindFramebuffer(GL_FRAMEBUFFER, fbo)

    glViewport(0, 0, WIDTH, HEIGHT)

    glClearColor(0.0, 0.0, 0.0, 0.0)

    glClear(GL_COLOR_BUFFER_BIT)

    glEnable(GL_BLEND)

    glBlendFunc(GL_ONE, GL_ONE)

    density_program.use()

    particle_vertices.draw(GL_POINTS)

    density_program.stop()

    # --------------------------------------
    # PASS 2: Reconstruct liquid surface
    # --------------------------------------

    glBindFramebuffer(GL_FRAMEBUFFER, 0)

    framebuffer_width, framebuffer_height = (
        window.get_framebuffer_size()
    )

    glViewport(
        0,
        0,
        framebuffer_width,
        framebuffer_height
    )

    glDisable(GL_BLEND)

    surface_program.use()

    glActiveTexture(GL_TEXTURE0)

    glBindTexture(GL_TEXTURE_2D, texture)

    surface_program["density_tex"] = 0

    screen_quad.draw(GL_TRIANGLES)

    surface_program.stop()

    glBindTexture(GL_TEXTURE_2D, 0)

    # FPS overlay

    glEnable(GL_BLEND)

    glBlendFunc(
        GL_SRC_ALPHA,
        GL_ONE_MINUS_SRC_ALPHA
    )

    fps.draw()


# ==========================================
# APPLICATION START
# ==========================================

pyglet.clock.schedule_interval(
    update,
    1.0 / 60.0
)

pyglet.app.run()