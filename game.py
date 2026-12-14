"""Window, events, and the main loop."""

import pygame

import config
import physics
import rendering


class Game:
    """Owns the window, event loop, and main-loop scheduling."""

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode(
            (config.WIDTH, config.HEIGHT), pygame.RESIZABLE
        )
        pygame.display.set_caption("N-Body")
        self.clock = pygame.time.Clock()
        self.width, self.height = self.screen.get_size()
        self.running = True
        self.trail = pygame.Surface((self.width, self.height))
        self.system = physics.ParticleSystem()
        self.mouse_held = False
        self.mouse_pos = (0, 0)
        self.emit_timer = 0.0
        # HUD font: prefer system CJK fonts, fall back to the default font
        self.font = pygame.font.SysFont(config.HUD_FONT_NAMES, config.HUD_FONT_SIZE)

    def handle_event(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            self.running = False
        elif event.type == pygame.VIDEORESIZE:
            self.on_resize((event.w, event.h))
        elif event.type == pygame.MOUSEMOTION:
            self.mouse_pos = event.pos
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.mouse_pos = event.pos
            self.mouse_held = True
            self.emit_timer = 0.0
            self.system.add(*event.pos)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.mouse_held = False

    def on_resize(self, size):
        width = max(1, int(size[0]))
        height = max(1, int(size[1]))
        self.screen = pygame.display.set_mode((width, height), pygame.RESIZABLE)
        self.width, self.height = width, height
        self.trail = pygame.Surface((width, height))
        physics.apply_boundary(self.system, width, height)
        self.system.prev_pos[:] = self.system.pos

    def update(self):
        dt = 1.0 / (config.FPS * config.SUBSTEPS)
        for _ in range(config.SUBSTEPS):
            self.system.step(dt)
            physics.clamp_speed(self.system)
            physics.apply_boundary(self.system, self.width, self.height)
        self._emit_while_held()

    def _emit_while_held(self):
        """While the left button is held, keep spawning particles at the cursor at a fixed interval."""
        if not self.mouse_held:
            return
        self.emit_timer += 1.0 / config.FPS
        while self.emit_timer >= config.EMIT_INTERVAL:
            self.emit_timer -= config.EMIT_INTERVAL
            if not self.system.add(*self.mouse_pos):
                break

    def draw(self):
        rendering.fade_trail(self.trail)
        rendering.draw_particles(self.trail, self.system, self.system.prev_pos)

        n = self.system.count
        self.system.prev_pos[:n] = self.system.pos[:n]

        self.screen.blit(self.trail, (0, 0))
        # Top-left HUD: current count / cap (drawn on screen, unaffected by trail fade)
        text = f"粒子: {n} / {config.MAX_PARTICLES}"
        rendering.draw_text(
            self.screen, text, self.font, config.HUD_COLOR,
            config.HUD_MARGIN, config.HUD_MARGIN,
            shadow_color=config.HUD_SHADOW_COLOR,
        )
        pygame.display.flip()

    def run(self):
        while self.running:
            for event in pygame.event.get():
                self.handle_event(event)
            self.update()
            self.draw()
            self.clock.tick(config.FPS)
        pygame.quit()
