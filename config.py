"""Global tunable parameters (tweak the feel by editing only this file)."""

import numpy as np

WIDTH = 1000
HEIGHT = 600
FPS = 60
SUBSTEPS = 2                 # Physics substeps per frame
G = 2.0e5                    # Gravitational strength (pixel units)
SOFTENING = 40.0             # Softening length (px); sets the minimum core scale
PARTICLE_RADIUS = 2.5        # Particle draw radius (px)
MAX_PARTICLES = 800          # Particle cap
EMIT_INTERVAL = 0.05         # Seconds between particles while holding the left button
MAX_COLOR_SPEED = 600.0      # Speed (px/s) mapped to the top of the color ramp
TRAIL_FADE = 20              # Per-frame trail fade amount (0-255)
MAX_SPEED = 2000.0           # Hard speed clamp (px/s) to prevent numerical blow-up
ACCEL_BLOCK = 32             # Row block size for acceleration (improves cache hits)
ACCEL_DTYPE = np.float32     # Precision for physics computation
COLOR_STOPS = (              # Speed color ramp: blue -> cyan -> yellow -> red
    (0.0, (40, 60, 255)),
    (0.35, (0, 220, 255)),
    (0.70, (255, 230, 0)),
    (1.0, (255, 60, 40)),
)
COLOR_LUT_SIZE = 256

# --- HUD (top-left particle counter) ---
HUD_FONT_SIZE = 22           # HUD font size (px)
HUD_FONT_NAMES = "microsoftyahei,simhei,simsun,arial"  # Candidate fonts, comma-separated, tried in order
HUD_COLOR = (235, 235, 235)  # HUD text color
HUD_SHADOW_COLOR = (0, 0, 0) # HUD shadow color (keeps text readable on any background)
HUD_MARGIN = 10              # Padding from the top-left window corner (px)
