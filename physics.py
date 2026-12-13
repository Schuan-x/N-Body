"""粒子数据与物理更新。

力模型只有软化引力：粒子之间没有碰撞或斥力，靠近时会直接互相穿过。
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
    """计算前 n 个粒子的加速度：仅软化引力。

    按行分块计算，使中间数组驻留在 CPU 缓存中，800 粒子下比
    一次性整矩阵计算快约一个数量级。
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
        # dx[i, j] = x_j - x_i，指向 j
        dx = p[None, :, 0] - block[:, None, 0]
        dy = p[None, :, 1] - block[:, None, 1]

        soft = dx * dx
        soft += dy * dy
        soft += eps2

        # 引力系数：G / (r² + ε²)^1.5
        inv = np.reciprocal(np.sqrt(soft))
        coef = inv / soft
        coef *= g

        acc[start:end, 0] = np.einsum("ij,ij->i", dx, coef)
        acc[start:end, 1] = np.einsum("ij,ij->i", dy, coef)

    return acc


def clamp_speed(system):
    """速度硬钳制，防止数值爆炸；顺带清理非有限值。"""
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
    """碰壁反弹：法向速度反向、切向不变，并把粒子约束在窗口内。"""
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
    """定长粒子池，用 numpy 数组存储位置与速度。"""

    def __init__(self, capacity=MAX_PARTICLES):
        self.capacity = capacity
        self.pos = np.zeros((capacity, 2), dtype=np.float64)
        self.vel = np.zeros((capacity, 2), dtype=np.float64)
        # 上一帧位置，仅供渲染补线使用
        self.prev_pos = np.zeros((capacity, 2), dtype=np.float64)
        self.count = 0

    def add(self, x, y):
        """在 (x, y) 生成一个静止粒子；到达上限时返回 False。"""
        if self.count >= self.capacity:
            return False
        self.pos[self.count] = (float(x), float(y))
        self.vel[self.count] = (0.0, 0.0)
        self.prev_pos[self.count] = (float(x), float(y))
        self.count += 1
        return True

    def positions(self):
        return self.pos[: self.count]

    def velocities(self):
        return self.vel[: self.count]

    def step(self, dt):
        """执行一个物理子步（半隐式欧拉，加速度用 float32 计算）。"""
        if self.count == 0:
            return
        acc = compute_acceleration(self.pos, self.count, ACCEL_DTYPE)
        self.vel[: self.count] += acc * dt
        self.pos[: self.count] += self.vel[: self.count] * dt
