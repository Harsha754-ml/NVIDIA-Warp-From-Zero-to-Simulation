# 05 — Differentiable Physics & Performance Profiling

## Automatic Differentiation with `wp.Tape`
Warp automatically generates **adjoint (backward) kernels** for differentiable `@wp.kernel` functions. Wrapping launches in `with wp.Tape():` records the execution graph so `tape.backward(loss)` computes exact gradients with respect to inputs marked `requires_grad=True`:

```python
tape = wp.Tape()
with tape:
    wp.launch(rollout_projectile, dim=1, inputs=[init_vel, pos_hist, target, loss, steps, dt, drag_k])
tape.backward(loss)
optimizer.step([init_vel.grad])
tape.zero()
```

See [`simulations/advanced/differentiable_physics.py`](../simulations/advanced/differentiable_physics.py) for a complete runnable optimization loop that discovers the exact launch velocity under nonlinear quadratic air drag.

## Performance Best Practices
1. **Exclude JIT compilation from timings**: Run warm-up launches first.
2. **Synchronize CUDA**: Always call `wp.synchronize()` before reading wall-clock timers.
3. **Avoid excessive host readbacks**: Only call `.numpy()` once per rendered frame, not per physics substep.
4. **Stay inside VRAM limits**: On a 6 GB laptop GPU (like RTX 4050), use `--preset medium` or `low` and guard large allocations with `estimate_vram_check()`.
5. **Use `wp.capture_begin/end/launch`** when launching many tiny kernels per substep to eliminate Python launch overhead.
