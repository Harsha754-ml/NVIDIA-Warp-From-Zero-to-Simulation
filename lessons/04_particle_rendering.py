import warp as wp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

wp.init()

# Simulation settings
NUM_PARTICLES = 1000
WIDTH = 10.0
HEIGHT = 10.0
DT = 1.0 / 60.0
BOUNCE = 0.85
DEVICE = "cuda:0"


@wp.kernel
def simulate(
    positions: wp.array(dtype=wp.vec2),
    velocities: wp.array(dtype=wp.vec2),
    dt: float,
    width: float,
    height: float,
    bounce: float
):
    i = wp.tid()

    p = positions[i]
    v = velocities[i]

    # Apply gravity
    v = v + wp.vec2(0.0, -9.81) * dt

    # Update position
    p = p + v * dt

    # Floor collision
    if p[1] < 0.0:
        p[1] = 0.0
        v[1] = -v[1] * bounce

    # Ceiling collision
    if p[1] > height:
        p[1] = height
        v[1] = -v[1] * bounce

    # Left wall collision
    if p[0] < 0.0:
        p[0] = 0.0
        v[0] = -v[0]

    # Right wall collision
    if p[0] > width:
        p[0] = width
        v[0] = -v[0]

    positions[i] = p
    velocities[i] = v


# Generate random positions and velocities
rng = np.random.default_rng(42)

initial_positions = rng.uniform(
    low=[0.0, 5.0],
    high=[WIDTH, HEIGHT],
    size=(NUM_PARTICLES, 2)
).astype(np.float32)

initial_velocities = rng.uniform(
    low=-3.0,
    high=3.0,
    size=(NUM_PARTICLES, 2)
).astype(np.float32)


# Transfer data to GPU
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


# Create graphical window
plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(8, 8))

fig.patch.set_facecolor("#080808")
ax.set_facecolor("#080808")

ax.set_xlim(0, WIDTH)
ax.set_ylim(0, HEIGHT)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.set_title("NVIDIA Warp — Particle Simulation")

particles = ax.scatter(
    initial_positions[:, 0],
    initial_positions[:, 1],
    s=5,
    c="#76B900",
    alpha=0.8
)


# Called for every animation frame
def update(frame):

    wp.launch(
        kernel=simulate,
        dim=NUM_PARTICLES,
        inputs=[
            positions,
            velocities,
            DT,
            WIDTH,
            HEIGHT,
            BOUNCE
        ],
        device=DEVICE
    )

    # Retrieve GPU positions
    data = positions.numpy()

    # Update particle graphics
    particles.set_offsets(data)

    return particles,


animation = FuncAnimation(
    fig,
    update,
    interval=1000 / 60,
    blit=False,
    cache_frame_data=False
)

plt.show()