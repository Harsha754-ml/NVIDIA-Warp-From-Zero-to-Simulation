import warp as wp

wp.init()

# Simulation settings
NUM_PARTICLES = 5
DT = 0.016
STEPS = 60


@wp.kernel
def simulate(
    positions: wp.array(dtype=wp.vec3),
    velocities: wp.array(dtype=wp.vec3),
    dt: float
):
    i = wp.tid()

    gravity = wp.vec3(0.0, -9.81, 0.0)

    velocities[i] = velocities[i] + gravity * dt
    positions[i] = positions[i] + velocities[i] * dt


# Initial particle positions
positions = wp.array(
    [
        wp.vec3(0.0, 10.0, 0.0),
        wp.vec3(1.0, 10.0, 0.0),
        wp.vec3(2.0, 10.0, 0.0),
        wp.vec3(3.0, 10.0, 0.0),
        wp.vec3(4.0, 10.0, 0.0)
    ],
    dtype=wp.vec3,
    device="cuda:0"
)

# Initial velocities are zero
velocities = wp.zeros(
    NUM_PARTICLES,
    dtype=wp.vec3,
    device="cuda:0"
)

print("Initial positions:")
print(positions.numpy())

# Run the simulation
for step in range(STEPS):
    wp.launch(
        kernel=simulate,
        dim=NUM_PARTICLES,
        inputs=[positions, velocities, DT],
        device="cuda:0"
    )

wp.synchronize()

print("Final positions:")
print(positions.numpy())

print("Final velocities:")
print(velocities.numpy())