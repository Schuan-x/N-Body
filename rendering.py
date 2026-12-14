"""渲染：速度着色与渐隐拖尾。"""

import numpy as np
import pygame

from config import COLOR_LUT_SIZE, COLOR_STOPS, MAX_COLOR_SPEED, PARTICLE_RADIUS, TRAIL_FADE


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


def fade_trail(trail):
    """每帧把上一帧的轨迹向黑色衰减一点，形成渐隐拖尾。"""
    fade = (TRAIL_FADE, TRAIL_FADE, TRAIL_FADE)
    trail.fill(fade, special_flags=pygame.BLEND_RGB_SUB)


def draw_particles(surface, system, prev_positions=None):
    """按速度着色把所有粒子画到轨迹层上。

    传入上一帧位置时，会在新旧位置之间补一条线段，避免高速粒子
    的拖尾断成一个个孤立的点。
    """
    n = system.count
    if n == 0:
        return
    pos = system.pos[:n]
    vel = system.vel[:n]
    speeds = np.hypot(vel[:, 0], vel[:, 1])
    radius = max(1, int(round(PARTICLE_RADIUS)))
    line_width = max(1, 2 * radius - 1)
    for i in range(n):
        color = speed_to_color(speeds[i])
        x1, y1 = int(pos[i, 0]), int(pos[i, 1])
        if prev_positions is not None:
            x0, y0 = int(prev_positions[i, 0]), int(prev_positions[i, 1])
            if (x0, y0) != (x1, y1):
                pygame.draw.line(surface, color, (x0, y0), (x1, y1), line_width)
        pygame.draw.circle(surface, color, (x1, y1), radius)


def draw_text(surface, text, font, color, x, y, shadow=True, shadow_color=(0, 0, 0)):
    """在 surface 上绘制一行文本，可选描一层阴影，返回所占 Rect。

    阴影让文字在任意拖尾背景上都清晰可读；返回 Rect 便于后续 HUD 元素
    做相对布局。
    """
    if shadow:
        surface.blit(font.render(text, True, shadow_color), (x + 1, y + 1))
    return surface.blit(font.render(text, True, color), (x, y))
