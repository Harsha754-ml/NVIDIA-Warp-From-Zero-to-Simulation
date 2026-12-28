import warp as wp

wp.init()

position = wp.vec3(1.0, 2.0, 3.0)
velocity = wp.vec3(2.0, 0.0, 1.0)

new_position = position + velocity

print("Position:", position)
print("Velocity:", velocity)
print("New position:", new_position)