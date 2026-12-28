import warp as wp

wp.init()


@wp.kernel
def square(numbers: wp.array(dtype=wp.float32)):
    i = wp.tid()
    numbers[i] = numbers[i] * numbers[i]


numbers = wp.array(
    [1, 2, 3, 4, 5],
    dtype=wp.float32,
    device="cuda:0"
)

wp.launch(
    kernel=square,
    dim=5,
    inputs=[numbers],
    device="cuda:0"
)

wp.synchronize()

print(numbers.numpy())