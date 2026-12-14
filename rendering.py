"""Rendering: speed-based coloring and fading trails."""

import numpy as np
import pygame

from config import COLOR_LUT_SIZE, COLOR_STOPS, MAX_COLOR_SPEED, PARTICLE_RADIUS, TRAIL_FADE


def build_color_lut(stops=COLOR_STOPS, size=COLOR_LUT_SIZE):
    """Expand color-ramp interpolation into a lookup table of `size` entries."""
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
    """Map speed to a color, clamped to the top entry beyond MAX_COLOR_SPEED."""
    if speed <= 0.0:
        return COLOR_LUT[0]
    t = min(speed / MAX_COLOR_SPEED, 1.0)
    return COLOR_LUT[int(t * (COLOR_LUT_SIZE - 1))]


def fade_trail(trail):
    """Fade the previous frame's trail toward black a little each frame, producing a fading trail."""
    fade = (TRAIL_FADE, TRAIL_FADE, TRAIL_FADE)
    trail.fill(fade, special_flags=pygame.BLEND_RGB_SUB)


def draw_particles(surface, system, prev_positions=None):
    """Draw all particles onto the trail layer, colored by speed.

    When previous-frame positions are given, a line segment is drawn between
    the old and new positions so fast particles don't leave broken, dotted trails.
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
    """Draw a line of text on `surface`, optionally with a shadow; return the occupied Rect.

    The shadow keeps text readable over any trail background, and the returned
    Rect makes it easy to lay out subsequent HUD elements relative to this one.
    """
    if shadow:
        surface.blit(font.render(text, True, shadow_color), (x + 1, y + 1))
    return surface.blit(font.render(text, True, color), (x, y))
