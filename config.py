"""全局可调参数（改手感只需要动这里）。"""

import numpy as np

WIDTH = 1000
HEIGHT = 600
FPS = 60
SUBSTEPS = 2                 # 每帧物理子步数
G = 2.0e5                    # 引力强度（像素单位）
SOFTENING = 40.0             # 引力软化长度（px），决定星核的最小尺度
PARTICLE_RADIUS = 2.5        # 粒子绘制半径（px）
MAX_PARTICLES = 800          # 粒子上限
EMIT_INTERVAL = 0.05         # 按住左键时每隔多少秒生成一个粒子
MAX_COLOR_SPEED = 600.0      # 速度着色上限（px/s）
TRAIL_FADE = 20              # 拖尾每帧衰减量（0-255）
MAX_SPEED = 2000.0           # 速度硬钳制（px/s），防止数值爆炸
ACCEL_BLOCK = 32             # 加速度分块行数（提升缓存命中）
ACCEL_DTYPE = np.float32     # 物理计算精度
COLOR_STOPS = (              # 速度着色色带：蓝 → 青 → 黄 → 红
    (0.0, (40, 60, 255)),
    (0.35, (0, 220, 255)),
    (0.70, (255, 230, 0)),
    (1.0, (255, 60, 40)),
)
COLOR_LUT_SIZE = 256
