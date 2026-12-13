"""N-Body 粒子引力沙盒。

用户用鼠标左键在画布上创建粒子，粒子之间通过软化引力相互吸引、
通过短程斥力相互排斥，形成持续流动、永不塌缩的自引力气团。
"""

import numpy as np
import pygame

# ---------------------------------------------------------------------------
# 可调参数（全部集中在这里，方便手动调手感）
# ---------------------------------------------------------------------------
WIDTH = 1000
HEIGHT = 600
FPS = 60
SUBSTEPS = 2                 # 每帧物理子步数
G = 4.0e5                    # 引力强度（像素单位）
SOFTENING = 12.0             # 引力软化长度（px），避免近距离发散
REPULSION_RADIUS = 18.0      # 斥力作用半径（px）
REPULSION_STRENGTH = 4000.0  # 斥力强度
PARTICLE_RADIUS = 2.5        # 粒子绘制半径（px）
MAX_PARTICLES = 800          # 粒子上限
MAX_COLOR_SPEED = 400.0      # 速度着色上限（px/s）
TRAIL_FADE = 20              # 拖尾每帧衰减量（0-255）
MAX_SPEED = 2000.0           # 速度硬钳制（px/s），防止数值爆炸
MIN_SEPARATION = 1e-3        # 完全重合粒子的确定性分离距离（px）
ACCEL_BLOCK = 32             # 加速度分块行数（提升缓存命中）
ACCEL_DTYPE = np.float32     # 物理计算精度
COLOR_STOPS = (              # 速度着色色带：蓝 → 青 → 黄 → 红
    (0.0, (40, 60, 255)),
    (0.35, (0, 220, 255)),
    (0.70, (255, 230, 0)),
    (1.0, (255, 60, 40)),
)
COLOR_LUT_SIZE = 256


def build_color_lut(stops=COLOR_STOPS, size=COLOR_LUT_SIZE):
    """把色带插值展开成 size 级查找表。"""
    lut = []
    for i in range(size):
        t = i / (size - 1)
        color = stops[-1][1]
        for k in range(len(stops) - 1):
            t0, c0 = stops[k]
            t1, c1 = stops[k + 1]
            if t0 <= t <= t1:
                f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
                color = tuple(
                    int(round(c0[j] + (c1[j] - c0[j]) * f)) for j in range(3)
                )
                break
        lut.append(color)
    return lut


COLOR_LUT = build_color_lut()


def speed_to_color(speed):
    """速度 → 颜色，超过 MAX_COLOR_SPEED 后钳制为最高档。"""
    if speed <= 0.0:
        return COLOR_LUT[0]
    t = min(speed / MAX_COLOR_SPEED, 1.0)
    return COLOR_LUT[int(t * (COLOR_LUT_SIZE - 1))]


def compute_acceleration(pos, n, dtype=None):
    """计算前 n 个粒子的加速度：软化引力 + 短程斥力。

    按行分块计算，使中间数组驻留在 CPU 缓存中，800 粒子下约为
    一次性整矩阵计算的 10 倍速度。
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
    k = ftype(REPULSION_STRENGTH)
    r0 = ftype(REPULSION_RADIUS)
    min_sep = ftype(MIN_SEPARATION)
    zero = ftype(0.0)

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

        # 斥力系数：仅 r < R0 时为负，抵掉引力并向外推
        r = np.sqrt(np.maximum(soft - eps2, zero))
        r = np.maximum(r, min_sep)
        coef -= k * np.maximum(r0 - r, zero) / r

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
        self.count = 0

    def add(self, x, y):
        """在 (x, y) 生成一个静止粒子；到达上限时返回 False。"""
        if self.count >= self.capacity:
            return False
        n = self.count
        if n:
            # 与已有粒子完全重合时给一个确定的微小偏移，避免方向退化
            dist2 = (self.pos[:n, 0] - x) ** 2 + (self.pos[:n, 1] - y) ** 2
            if np.any(dist2 < MIN_SEPARATION * MIN_SEPARATION):
                x = x + MIN_SEPARATION
                y = y + MIN_SEPARATION
        self.pos[n] = (float(x), float(y))
        self.vel[n] = (0.0, 0.0)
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


class Game:
    """窗口、事件循环与主循环调度。"""

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT), pygame.RESIZABLE)
        pygame.display.set_caption("N-Body")
        self.clock = pygame.time.Clock()
        self.width, self.height = self.screen.get_size()
        self.running = True
        self.trail = pygame.Surface((self.width, self.height))
        self.system = ParticleSystem()

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.running = False
        elif event.type == pygame.VIDEORESIZE:
            self.on_resize((event.w, event.h))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.system.add(*event.pos)

    def on_resize(self, size):
        width = max(1, int(size[0]))
        height = max(1, int(size[1]))
        self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
        self.width, self.height = width, height
        self.trail = pygame.Surface((width, height))
        apply_boundary(self.system, width, height)

    def update(self):
        dt = 1.0 / (FPS * SUBSTEPS)
        for _ in range(SUBSTEPS):
            self.system.step(dt)
            clamp_speed(self.system)
            apply_boundary(self.system, self.width, self.height)

    def draw(self):
        fade = (TRAIL_FADE, TRAIL_FADE, TRAIL_FADE)
        self.trail.fill(fade, special_flags=pygame.BLEND_RGB_SUB)

        n = self.system.count
        if n:
            pos = self.system.pos[:n]
            vel = self.system.vel[:n]
            speeds = np.hypot(vel[:, 0], vel[:, 1])
            radius = max(1, int(round(PARTICLE_RADIUS)))
            for i in range(n):
                pygame.draw.circle(
                    self.trail,
                    speed_to_color(speeds[i]),
                    (int(pos[i, 0]), int(pos[i, 1])),
                    radius,
                )

        self.screen.blit(self.trail, (0, 0))
        pygame.display.flip()

    def run(self):
        while self.running:
            for event in pygame.event.get():
                self.handle_event(event)
            self.update()
            self.draw()
            self.clock.tick(FPS)
        pygame.quit()


def main():
    Game().run()


if __name__ == "__main__":
    main()
