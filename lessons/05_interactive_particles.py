import warp as wp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

wp.init()

NUM_PARTICLES = 5000
WIDTH = 10.0
HEIGHT = 10.0
DT = 1.0 / 60.0
DEVICE = "cuda:0"

mouse_x = 5.0
mouse_y = 5.0
mouse_force = 0.0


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

    # Calculate direction towards mouse
    direction = mouse - p
    distance = wp.length(direction)

    # Apply attraction or repulsion
    if distance > 0.01:
        acceleration = (
            direction / distance
            * force
            / (1.0 + distance)
        )

        v = v + acceleration * dt

    # Reduce velocity gradually
    v = v * 0.995

    # Update position
    p = p + v * dt

    # Boundary collision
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


# Generate particles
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


# Create window
plt.style.use("dark_background")

fig, ax = plt.subplots(figsize=(8, 8))

fig.patch.set_facecolor("#050505")
ax.set_facecolor("#050505")

ax.set_xlim(0, WIDTH)
ax.set_ylim(0, HEIGHT)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])

ax.set_title("Left: Attract | Right: Repel")

particles = ax.scatter(
    initial_positions[:, 0],
    initial_positions[:, 1],
    s=3,
    c="#76B900",
    alpha=0.7
)


# Mouse movement
def on_move(event):
    global mouse_x, mouse_y

    if event.inaxes == ax:
        mouse_x = event.xdata
        mouse_y = event.ydata


# Mouse button pressed
def on_press(event):
    global mouse_force

    if event.inaxes != ax:
        return

    on_move(event)

    if event.button == 1:
        mouse_force = 50.0

    elif event.button == 3:
        mouse_force = -50.0


# Mouse button released
def on_release(event):
    global mouse_force
    mouse_force = 0.0


# Reset force if mouse leaves window
def on_leave(event):
    global mouse_force
    mouse_force = 0.0


# Register mouse events
fig.canvas.mpl_connect(
    "motion_notify_event", on_move
)

fig.canvas.mpl_connect(
    "button_press_event", on_press
)

fig.canvas.mpl_connect(
    "button_release_event", on_release
)

fig.canvas.mpl_connect(
    "figure_leave_event", on_leave
)


# Animation loop
def update(frame):

    wp.launch(
        kernel=simulate,
        dim=NUM_PARTICLES,
        inputs=[
            positions,
            velocities,
            wp.vec2(mouse_x, mouse_y),
            mouse_force,
            DT
        ],
        device=DEVICE
    )

    particles.set_offsets(positions.numpy())

    return particles,


animation = FuncAnimation(
    fig,
    update,
    interval=1000 / 60,
    blit=False,
    cache_frame_data=False
)

plt.show()