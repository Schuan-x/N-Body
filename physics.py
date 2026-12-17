"""Particle data and physics updates.

The only force is softened gravity: no collisions or repulsion, so
particles pass straight through one another at close range.
"""

import numpy as np

from config import (
    ACCEL_BLOCK,
    ACCEL_DTYPE,
    G,
    MAX_PARTICLES,
    MAX_SPEED,
    PARTICLE_RADIUS,
    SOFTENING,
)


def compute_acceleration(pos, n, dtype=None):
    """Compute accelerations of the first n particles (softened gravity only).

    Computed in row blocks so intermediate arrays stay in the CPU cache;
    about an order of magnitude faster than a full-matrix pass at 800 particles.
    """
    if dtype is None:
        dtype = pos.dtype if np.issubdtype(pos.dtype, np.floating) else np.float64
    np_dtype = np.dtype(dtype)
    ftype = np_dtype.type
    acc = np.zeros((n, 2), dtype=np_dtype)
    if n < 2:
        return acc

    p = pos[:n].astype(np_dtype, copy=False)
    eps2 = ftype(SOFTENING * SOFTENING)
    g = ftype(G)

    for start in range(0, n, ACCEL_BLOCK):
        end = min(start + ACCEL_BLOCK, n)
        block = p[start:end]
        # dx[i, j] = x_j - x_i, pointing toward j
        dx = p[None, :, 0] - block[:, None, 0]
        dy = p[None, :, 1] - block[:, None, 1]

        soft = dx * dx
        soft += dy * dy
        soft += eps2

        # Gravity coefficient: G / (r^2 + eps^2)^1.5
        inv = np.reciprocal(np.sqrt(soft))
        coef = inv / soft
        coef *= g

        acc[start:end, 0] = np.einsum("ij,ij->i", dx, coef)
        acc[start:end, 1] = np.einsum("ij,ij->i", dy, coef)

    return acc


def clamp_speed(system):
    """Hard-clamp speed to prevent blow-up; also sanitizes non-finite values."""
    n = system.count
    if n == 0:
        return
    vel = system.vel[:n]
    vel[~np.isfinite(vel)] = 0.0
    speed = np.hypot(vel[:, 0], vel[:, 1])
    over = speed > MAX_SPEED
    if np.any(over):
        vel[over] *= (MAX_SPEED / speed[over])[:, None]


def apply_boundary(system, width, height):
    """Bounce off walls: reverse normal velocity, keep tangential velocity, and clamp particles inside the window."""
    n = system.count
    if n == 0:
        return
    pos = system.pos[:n]
    vel = system.vel[:n]

    pos[~np.isfinite(pos)] = 0.0
    vel[~np.isfinite(vel)] = 0.0

    for axis, limit in ((0, float(width)), (1, float(height))):
        margin = min(PARTICLE_RADIUS, max(limit / 2.0, 0.0))
        p = pos[:, axis]
        v = vel[:, axis]
        low = p < margin
        high = p > limit - margin
        p[low] = margin
        v[low] = np.abs(v[low])
        p[high] = limit - margin
        v[high] = -np.abs(v[high])


class ParticleSystem:
    """Fixed-size particle pool storing positions and velocities in numpy arrays."""

    def __init__(self, capacity=MAX_PARTICLES):
        self.capacity = capacity
        self.pos = np.zeros((capacity, 2), dtype=np.float64)
        self.vel = np.zeros((capacity, 2), dtype=np.float64)
        # Previous-frame positions, used only for trail line interpolation
        self.prev_pos = np.zeros((capacity, 2), dtype=np.float64)
        self.count = 0

    def add(self, x, y):
        """Spawn a particle at rest at (x, y); return False when the pool is full."""
        if self.count >= self.capacity:
            return False
        self.pos[self.count] = (float(x), float(y))
        self.vel[self.count] = (0.0, 0.0)
        self.prev_pos[self.count] = (float(x), float(y))
        self.count += 1
        return True

    def clear(self):
        """Remove all particles from the pool."""
        self.count = 0

    def positions(self):
        return self.pos[: self.count]

    def velocities(self):
        return self.vel[: self.count]

    def step(self, dt):
        """Advance one physics substep (semi-implicit Euler; acceleration in float32)."""
        if self.count == 0:
            return
        acc = compute_acceleration(self.pos, self.count, ACCEL_DTYPE)
        self.vel[: self.count] += acc * dt
        self.pos[: self.count] += self.vel[: self.count] * dt
