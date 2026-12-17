"""Automated tests for N-Body.

All tests run headless (SDL dummy video driver).
Run with: python -m unittest -v test_nbody.py
"""

import os
import time
import unittest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

import config
import game as game_module
import physics
import rendering


class SkeletonTest(unittest.TestCase):
    """Window, events, and main-loop skeleton."""

    def setUp(self):
        pygame.init()
        self.game = game_module.Game()

    def tearDown(self):
        pygame.quit()

    def test_constants_present(self):
        for name in (
            "WIDTH", "HEIGHT", "FPS", "SUBSTEPS", "G", "SOFTENING",
            "PARTICLE_RADIUS", "MAX_PARTICLES", "MAX_COLOR_SPEED",
            "TRAIL_FADE", "MAX_SPEED", "ACCEL_BLOCK", "COLOR_STOPS",
            "COLOR_LUT_SIZE",
            "HUD_FONT_SIZE", "HUD_FONT_NAMES", "HUD_COLOR",
            "HUD_SHADOW_COLOR", "HUD_MARGIN",
        ):
            self.assertTrue(hasattr(config, name), f"missing constant {name}")
        self.assertEqual(config.MAX_PARTICLES, 800)
        self.assertEqual(config.FPS, 60)

    def test_initial_window_size(self):
        self.assertEqual(self.game.screen.get_size(), (config.WIDTH, config.HEIGHT))
        self.assertEqual(
            (self.game.width, self.game.height), (config.WIDTH, config.HEIGHT)
        )
        self.assertEqual(self.game.trail.get_size(), (config.WIDTH, config.HEIGHT))

    def test_esc_stops_loop(self):
        self.assertTrue(self.game.running)
        self.game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
        self.assertFalse(self.game.running)

    def test_quit_stops_loop(self):
        self.game.handle_event(pygame.event.Event(pygame.QUIT))
        self.assertFalse(self.game.running)

    def test_unrelated_key_keeps_running(self):
        self.game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_a))
        self.assertTrue(self.game.running)

    def test_resize_updates_state(self):
        self.game.handle_event(
            pygame.event.Event(pygame.VIDEORESIZE, w=640, h=480, size=(640, 480))
        )
        self.assertEqual((self.game.width, self.game.height), (640, 480))
        self.assertEqual(self.game.screen.get_size(), (640, 480))
        self.assertEqual(self.game.trail.get_size(), (640, 480))

    def test_resize_rejects_zero_size(self):
        self.game.on_resize((0, 0))
        self.assertEqual((self.game.width, self.game.height), (1, 1))


class ParticleCreationTest(unittest.TestCase):
    """Particle pool and left-click creation."""

    def setUp(self):
        pygame.init()
        self.game = game_module.Game()

    def tearDown(self):
        pygame.quit()

    def _click(self, pos, button=1):
        self.game.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos)
        )

    def test_click_creates_one_particle_at_rest(self):
        self._click((123, 45))
        self.assertEqual(self.game.system.count, 1)
        self.assertEqual(tuple(self.game.system.pos[0]), (123.0, 45.0))
        self.assertEqual(tuple(self.game.system.vel[0]), (0.0, 0.0))

    def test_each_click_adds_exactly_one(self):
        for i in range(3):
            self._click((100 + i * 10, 200))
        self.assertEqual(self.game.system.count, 3)
        self.assertEqual(self.game.system.pos[2, 0], 120)
        self.assertEqual(self.game.system.pos[2, 1], 200)

    def test_right_click_ignored(self):
        self._click((10, 10), button=3)
        self.assertEqual(self.game.system.count, 0)

    def test_mouse_button_up_ignored(self):
        self.game.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(10, 10))
        )
        self.assertEqual(self.game.system.count, 0)

    def test_holding_emits_continuously(self):
        self._click((500, 400))
        for _ in range(30):
            self.game.update()
        # ~0.5 s held at one per 0.05 s, plus the one spawned on the initial press
        self.assertGreaterEqual(self.game.system.count, 9)
        self.assertLessEqual(self.game.system.count, 13)

    def test_release_stops_emitting(self):
        self._click((500, 400))
        for _ in range(6):
            self.game.update()
        held_count = self.game.system.count
        self.game.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(500, 400))
        )
        for _ in range(30):
            self.game.update()
        self.assertEqual(self.game.system.count, held_count)

    def test_hold_emits_at_mouse_position(self):
        self.game.handle_event(
            pygame.event.Event(pygame.MOUSEMOTION, pos=(200, 150), rel=(0, 0), buttons=(1, 0, 0))
        )
        self._click((200, 150))
        for _ in range(12):
            self.game.update()
        self.assertGreater(self.game.system.count, 1)
        np.testing.assert_allclose(
            self.game.system.positions(), np.tile([200.0, 150.0], (self.game.system.count, 1))
        )

    def test_drag_emits_along_new_mouse_position(self):
        self._click((100, 300))
        self.game.handle_event(
            pygame.event.Event(pygame.MOUSEMOTION, pos=(900, 300), rel=(800, 0), buttons=(1, 0, 0))
        )
        for _ in range(12):
            self.game.update()
        self.assertGreater(self.game.system.count, 1)
        # The first particle stays near its spawn point; later ones spawn at the dragged position
        self.assertLess(abs(self.game.system.pos[0, 0] - 100.0), 1.0)
        self.assertLess(abs(self.game.system.pos[0, 1] - 300.0), 1.0)
        np.testing.assert_allclose(
            self.game.system.pos[1: self.game.system.count],
            np.tile([900.0, 300.0], (self.game.system.count - 1, 1)),
            atol=1.0,
        )

    def test_capacity_limit(self):
        system = physics.ParticleSystem(capacity=3)
        self.assertTrue(system.add(1, 1))
        self.assertTrue(system.add(2, 2))
        self.assertTrue(system.add(3, 3))
        self.assertFalse(system.add(4, 4))
        self.assertEqual(system.count, 3)

    def test_capacity_limit_via_events(self):
        for i in range(config.MAX_PARTICLES + 5):
            self._click((i % 900, i % 700))
        self.assertEqual(self.game.system.count, config.MAX_PARTICLES)

    def test_c_key_clears_particles_and_trail(self):
        self._click((300, 300))
        self.game.draw()
        self.game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
        self.assertEqual(self.game.system.count, 0)
        r, g, b, _ = self.game.trail.get_at((300, 300))
        self.assertEqual((r, g, b), (0, 0, 0))

    def test_clear_stops_hold_spawning(self):
        self._click((500, 400))
        for _ in range(6):
            self.game.update()
        self.game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
        self.assertEqual(self.game.system.count, 0)
        for _ in range(30):
            self.game.update()
        self.assertEqual(self.game.system.count, 0)

    def test_ime_intercepted_c_key_still_clears(self):
        self._click((300, 300))
        # With a CJK IME active, Windows reports key 229 (VK_PROCESSKEY) but keeps the C scancode
        self.game.handle_event(
            pygame.event.Event(pygame.KEYDOWN, key=229, scancode=pygame.KSCAN_C, unicode="")
        )
        self.assertEqual(self.game.system.count, 0)

    def test_can_spawn_again_after_clear(self):
        self._click((100, 100))
        self.game.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c))
        self._click((200, 200))
        self.assertEqual(self.game.system.count, 1)
        self.assertEqual(tuple(self.game.system.pos[0]), (200.0, 200.0))

    def test_overlapping_clicks_allowed(self):
        self._click((300, 300))
        self._click((300, 300))
        self.assertEqual(self.game.system.count, 2)
        np.testing.assert_allclose(
            self.game.system.pos[0], self.game.system.pos[1]
        )

    def test_slices_match_count(self):
        for i in range(5):
            self._click((i * 100, 100))
        self.assertEqual(len(self.game.system.positions()), 5)
        self.assertEqual(len(self.game.system.velocities()), 5)
        self.assertEqual(self.game.system.pos.dtype, np.float64)


class PhysicsTest(unittest.TestCase):
    """Pure gravity, no collisions: particles pass through each other at close range."""

    def setUp(self):
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def test_single_particle_has_no_acceleration(self):
        acc = physics.compute_acceleration(np.zeros((1, 2)), 1)
        np.testing.assert_allclose(acc, 0.0)

    def test_gravity_pulls_together(self):
        pos = np.array([[0.0, 0.0], [200.0, 0.0]])
        acc = physics.compute_acceleration(pos, 2)
        self.assertGreater(acc[0, 0], 0.0)
        self.assertLess(acc[1, 0], 0.0)
        self.assertAlmostEqual(acc[0, 0], -acc[1, 0], places=10)
        self.assertAlmostEqual(acc[0, 1], 0.0, places=10)
        self.assertAlmostEqual(acc[1, 1], 0.0, places=10)

    def test_gravity_magnitude_matches_formula(self):
        r = 200.0
        pos = np.array([[0.0, 0.0], [r, 0.0]])
        acc = physics.compute_acceleration(pos, 2)
        expected = config.G * r / (r * r + config.SOFTENING ** 2) ** 1.5
        self.assertAlmostEqual(acc[0, 0], expected, delta=expected * 1e-12)

    def test_close_range_is_pure_gravity_no_barrier(self):
        r = 5.0
        pos = np.array([[0.0, 0.0], [r, 0.0]])
        acc = physics.compute_acceleration(pos, 2)
        expected = config.G * r / (r * r + config.SOFTENING ** 2) ** 1.5
        self.assertAlmostEqual(acc[0, 0], expected, delta=expected * 1e-12)
        # Only attraction at close range; no repulsion pushing particles apart
        self.assertGreater(acc[0, 0], 0.0)
        self.assertLess(acc[1, 0], 0.0)

    def test_newton_third_law_holds(self):
        rng = np.random.default_rng(0)
        pos = rng.uniform(0, 500, size=(50, 2))
        acc = physics.compute_acceleration(pos, 50)
        np.testing.assert_allclose(acc.sum(axis=0), 0.0, atol=1e-6)

    def test_coincident_particles_produce_finite_values(self):
        pos = np.array([[300.0, 300.0], [300.0, 300.0]])
        acc = physics.compute_acceleration(pos, 2)
        self.assertTrue(np.all(np.isfinite(acc)))

        system = physics.ParticleSystem()
        system.add(300, 300)
        system.add(300, 300)
        for _ in range(10):
            system.step(1.0 / (config.FPS * config.SUBSTEPS))
        self.assertTrue(np.all(np.isfinite(system.pos[: system.count])))

    def test_static_pair_moves_closer(self):
        system = physics.ParticleSystem()
        system.add(100, 400)
        system.add(600, 400)
        before = abs(system.pos[1, 0] - system.pos[0, 0])
        for _ in range(30):
            system.step(1.0 / (config.FPS * config.SUBSTEPS))
        after = abs(system.pos[1, 0] - system.pos[0, 0])
        self.assertLess(after, before)

    def test_head_on_particles_pass_through(self):
        system = physics.ParticleSystem()
        system.add(500, 300)
        system.add(500, 500)
        system.vel[0] = (0.0, 80.0)
        system.vel[1] = (0.0, -80.0)
        for _ in range(240):
            system.step(1.0 / (config.FPS * config.SUBSTEPS))
        # After the head-on pass their vertical order swaps, proving they passed through each other
        self.assertGreater(system.pos[0, 1], system.pos[1, 1])
        # Velocity is purely vertical, with no lateral deflection
        self.assertAlmostEqual(system.pos[0, 0], 500.0, places=9)
        self.assertAlmostEqual(system.pos[1, 0], 500.0, places=9)
        # Not bounced back: still moving in the original direction
        self.assertGreater(system.vel[0, 1], 0.0)
        self.assertLess(system.vel[1, 1], 0.0)

    def test_no_nan_after_long_run(self):
        rng = np.random.default_rng(42)
        system = physics.ParticleSystem()
        for x, y in rng.uniform(
            (0.1 * config.WIDTH, 0.1 * config.HEIGHT),
            (0.9 * config.WIDTH, 0.9 * config.HEIGHT),
            size=(20, 2),
        ):
            system.add(x, y)
        for _ in range(2000):
            system.step(1.0 / (config.FPS * config.SUBSTEPS))
        self.assertTrue(np.all(np.isfinite(system.pos[: system.count])))
        self.assertTrue(np.all(np.isfinite(system.vel[: system.count])))

    def test_game_update_runs_physics(self):
        game = game_module.Game()
        game.system.add(100, 400)
        game.system.add(600, 400)
        before = abs(game.system.pos[1, 0] - game.system.pos[0, 0])
        game.update()
        after = abs(game.system.pos[1, 0] - game.system.pos[0, 0])
        self.assertLess(after, before)
        pygame.quit()


class BoundaryTest(unittest.TestCase):
    """Wall bouncing and numerical robustness."""

    def setUp(self):
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def _one_particle(self, x, y, vx=0.0, vy=0.0):
        system = physics.ParticleSystem()
        system.add(x, y)
        system.vel[0] = (vx, vy)
        return system

    def test_right_wall_reverses_normal(self):
        system = self._one_particle(config.WIDTH - 1, 400, vx=500.0, vy=120.0)
        physics.apply_boundary(system, config.WIDTH, config.HEIGHT)
        self.assertAlmostEqual(
            system.pos[0, 0], config.WIDTH - config.PARTICLE_RADIUS
        )
        self.assertAlmostEqual(system.vel[0, 0], -500.0)
        self.assertAlmostEqual(system.vel[0, 1], 120.0)

    def test_left_wall_reverses_normal(self):
        system = self._one_particle(1, 400, vx=-300.0)
        physics.apply_boundary(system, config.WIDTH, config.HEIGHT)
        self.assertAlmostEqual(system.pos[0, 0], config.PARTICLE_RADIUS)
        self.assertAlmostEqual(system.vel[0, 0], 300.0)

    def test_top_and_bottom_walls(self):
        top = self._one_particle(400, 1, vy=-200.0)
        physics.apply_boundary(top, config.WIDTH, config.HEIGHT)
        self.assertAlmostEqual(top.pos[0, 1], config.PARTICLE_RADIUS)
        self.assertAlmostEqual(top.vel[0, 1], 200.0)

        bottom = self._one_particle(400, config.HEIGHT - 1, vy=200.0)
        physics.apply_boundary(bottom, config.WIDTH, config.HEIGHT)
        self.assertAlmostEqual(
            bottom.pos[0, 1], config.HEIGHT - config.PARTICLE_RADIUS
        )
        self.assertAlmostEqual(bottom.vel[0, 1], -200.0)

    def test_bounce_preserves_speed(self):
        system = self._one_particle(
            config.WIDTH - 1, 400, vx=400.0, vy=300.0
        )
        before = float(np.hypot(*system.vel[0]))
        physics.apply_boundary(system, config.WIDTH, config.HEIGHT)
        after = float(np.hypot(*system.vel[0]))
        self.assertAlmostEqual(before, after, places=10)

    def test_resize_shrinks_and_clamps_inside(self):
        game = game_module.Game()
        for pos in ((900, 700), (50, 50)):
            game.system.add(*pos)
        game.on_resize((400, 300))
        pos = game.system.positions()
        self.assertTrue(np.all(pos[:, 0] >= config.PARTICLE_RADIUS - 1e-9))
        self.assertTrue(np.all(pos[:, 0] <= 400 - config.PARTICLE_RADIUS + 1e-9))
        self.assertTrue(np.all(pos[:, 1] >= config.PARTICLE_RADIUS - 1e-9))
        self.assertTrue(np.all(pos[:, 1] <= 300 - config.PARTICLE_RADIUS + 1e-9))

    def test_resize_grows_keeps_positions(self):
        game = game_module.Game()
        game.system.add(500, 400)
        game.on_resize((1600, 1200))
        np.testing.assert_allclose(game.system.pos[0], (500, 400))

    def test_clamp_speed_magnitude_and_direction(self):
        system = self._one_particle(400, 400, vx=3000.0, vy=4000.0)
        physics.clamp_speed(system)
        speed = float(np.hypot(*system.vel[0]))
        self.assertAlmostEqual(speed, config.MAX_SPEED, places=8)
        self.assertAlmostEqual(
            system.vel[0, 0] / system.vel[0, 1], 3000.0 / 4000.0, places=10
        )

    def test_clamp_speed_ignores_normal_speed(self):
        system = self._one_particle(400, 400, vx=100.0, vy=50.0)
        physics.clamp_speed(system)
        np.testing.assert_allclose(system.vel[0], (100.0, 50.0))

    def test_nonfinite_state_is_sanitized(self):
        system = self._one_particle(
            float("nan"), float("inf"), vx=float("nan"), vy=float("inf")
        )
        physics.clamp_speed(system)
        physics.apply_boundary(system, config.WIDTH, config.HEIGHT)
        self.assertTrue(np.all(np.isfinite(system.pos[0])))
        self.assertTrue(np.all(np.isfinite(system.vel[0])))
        self.assertLessEqual(system.pos[0, 0], config.WIDTH)
        self.assertLessEqual(system.pos[0, 1], config.HEIGHT)

    def test_fast_particle_cannot_escape(self):
        system = self._one_particle(
            config.WIDTH - 3, 400, vx=config.MAX_SPEED
        )
        for _ in range(10):
            system.step(1.0 / (config.FPS * config.SUBSTEPS))
            physics.clamp_speed(system)
            physics.apply_boundary(system, config.WIDTH, config.HEIGHT)
        self.assertLessEqual(system.pos[0, 0], config.WIDTH)
        self.assertGreaterEqual(system.pos[0, 0], 0.0)

    def test_many_particles_stay_in_bounds(self):
        rng = np.random.default_rng(7)
        game = game_module.Game()
        for x, y in rng.uniform(
            (0.1 * config.WIDTH, 0.1 * config.HEIGHT),
            (0.9 * config.WIDTH, 0.9 * config.HEIGHT),
            size=(300, 2),
        ):
            game.system.add(x, y)
        for _ in range(300):
            game.update()
        pos = game.system.positions()
        self.assertTrue(np.all(np.isfinite(pos)))
        self.assertTrue(np.all(pos[:, 0] >= 0.0))
        self.assertTrue(np.all(pos[:, 0] <= config.WIDTH))
        self.assertTrue(np.all(pos[:, 1] >= 0.0))
        self.assertTrue(np.all(pos[:, 1] <= config.HEIGHT))


class RenderingTest(unittest.TestCase):
    """Speed coloring and trail rendering."""

    def setUp(self):
        pygame.init()
        self.game = game_module.Game()

    def tearDown(self):
        pygame.quit()

    def test_lut_size(self):
        self.assertEqual(len(rendering.COLOR_LUT), config.COLOR_LUT_SIZE)

    def test_lut_endpoints_match_stops(self):
        self.assertEqual(rendering.COLOR_LUT[0], config.COLOR_STOPS[0][1])
        self.assertEqual(rendering.COLOR_LUT[-1], config.COLOR_STOPS[-1][1])

    def test_zero_speed_is_cold_color(self):
        self.assertEqual(
            rendering.speed_to_color(0.0), config.COLOR_STOPS[0][1]
        )

    def test_negative_speed_is_cold_color(self):
        self.assertEqual(rendering.speed_to_color(-5.0), rendering.COLOR_LUT[0])

    def test_speed_above_max_is_clamped(self):
        self.assertEqual(
            rendering.speed_to_color(config.MAX_COLOR_SPEED),
            rendering.COLOR_LUT[-1],
        )
        self.assertEqual(rendering.speed_to_color(1e9), rendering.COLOR_LUT[-1])

    def test_mid_speed_is_near_cyan(self):
        color = rendering.speed_to_color(0.35 * config.MAX_COLOR_SPEED)
        for got, want in zip(color, (0, 220, 255)):
            self.assertLessEqual(abs(got - want), 8)

    def test_trail_fades_toward_black(self):
        self.game.trail.fill((255, 255, 255))
        self.game.draw()
        self.assertLess(self.game.trail.get_at((100, 100))[0], 255)

    def test_particle_is_drawn(self):
        self.game.system.add(300, 300)
        self.game.draw()
        r, g, b, _ = self.game.trail.get_at((300, 300))
        self.assertGreater(max(r, g, b), 0)

    def test_trail_persists_after_particle_moves(self):
        self.game.system.add(300, 300)
        self.game.draw()
        self.game.system.pos[0] = (700, 300)
        self.game.draw()
        r, g, b, _ = self.game.trail.get_at((300, 300))
        self.assertGreater(max(r, g, b), 0)

    def test_fast_motion_trail_is_continuous(self):
        self.game.system.add(100, 300)
        self.game.draw()
        # Move a long way in one frame; the gap must be filled, not left as two endpoints
        self.game.system.pos[0] = (900, 300)
        self.game.draw()
        r, g, b, _ = self.game.trail.get_at((500, 300))
        self.assertGreater(max(r, g, b), 0)

    def test_new_particle_has_no_history_trail(self):
        self.game.system.add(800, 500)
        self.game.draw()
        # A new particle must not drag a line from the screen origin
        r, g, b, _ = self.game.trail.get_at((400, 250))
        self.assertEqual((r, g, b), (0, 0, 0))

    def test_moving_particle_leaves_continuous_path(self):
        self.game.system.add(100, 300)
        self.game.system.vel[0] = (600.0, 0.0)
        for _ in range(5):
            self.game.update()
            self.game.draw()
        for x in (110, 130, 150):
            r, g, b, _ = self.game.trail.get_at((x, 300))
            self.assertGreater(max(r, g, b), 0, f"trail is broken at ({x}, 300)")

    def test_resize_rebuilds_trail(self):
        self.game.on_resize((320, 240))
        self.assertEqual(self.game.trail.get_size(), (320, 240))
        self.assertEqual(self.game.screen.get_size(), (320, 240))

    def test_hud_count_visible_in_topleft(self):
        # Place the particle far from the top-left so its trail can't pollute the HUD region
        self.game.screen.fill((0, 0, 0))
        self.game.system.add(700, 500)
        self.game.draw()
        region = pygame.surfarray.array3d(
            self.game.screen.subsurface(pygame.Rect(0, 0, 240, 44))
        )
        self.assertGreater(int(region.max()), 0, "top-left HUD was not drawn")

    def test_draw_text_returns_nonempty_rect(self):
        surf = pygame.Surface((200, 60))
        rect = rendering.draw_text(
            surf, "hello", self.game.font, (255, 255, 255), 5, 5
        )
        self.assertIsInstance(rect, pygame.Rect)
        self.assertGreater(rect.width, 0)
        self.assertGreater(rect.height, 0)
        self.assertEqual(rect.topleft, (5, 5))


class PerformanceTest(unittest.TestCase):
    """Performance at the 800-particle scale."""

    def setUp(self):
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def test_800_particles_update_within_budget(self):
        game = game_module.Game()
        rng = np.random.default_rng(11)
        for x, y in rng.uniform(
            (0.1 * config.WIDTH, 0.1 * config.HEIGHT),
            (0.9 * config.WIDTH, 0.9 * config.HEIGHT),
            (config.MAX_PARTICLES, 2),
        ):
            game.system.add(x, y)
        for _ in range(5):
            game.update()
        frames = 30
        start = time.perf_counter()
        for _ in range(frames):
            game.update()
        average_ms = (time.perf_counter() - start) / frames * 1000
        self.assertLess(average_ms, 12.0, f"800-particle physics took {average_ms:.2f} ms")

    def test_800_particles_draw_within_budget(self):
        game = game_module.Game()
        rng = np.random.default_rng(12)
        for x, y in rng.uniform(
            (0.1 * config.WIDTH, 0.1 * config.HEIGHT),
            (0.9 * config.WIDTH, 0.9 * config.HEIGHT),
            (config.MAX_PARTICLES, 2),
        ):
            game.system.add(x, y)
        for _ in range(5):
            game.draw()
        frames = 30
        start = time.perf_counter()
        for _ in range(frames):
            game.draw()
        average_ms = (time.perf_counter() - start) / frames * 1000
        self.assertLess(average_ms, 4.0, f"800-particle rendering took {average_ms:.2f} ms")

    def test_full_frame_fits_60fps_budget(self):
        game = game_module.Game()
        rng = np.random.default_rng(13)
        for x, y in rng.uniform(
            (0.1 * config.WIDTH, 0.1 * config.HEIGHT),
            (0.9 * config.WIDTH, 0.9 * config.HEIGHT),
            (config.MAX_PARTICLES, 2),
        ):
            game.system.add(x, y)
        for _ in range(5):
            game.update()
            game.draw()
        frames = 30
        start = time.perf_counter()
        for _ in range(frames):
            game.update()
            game.draw()
        average_ms = (time.perf_counter() - start) / frames * 1000
        self.assertLess(
            average_ms, 1000.0 / config.FPS, f"full frame took {average_ms:.2f} ms"
        )


class StabilityTest(unittest.TestCase):
    """Long runs: no NaNs, no escaping particles, no freezing."""

    def setUp(self):
        pygame.init()

    def tearDown(self):
        pygame.quit()

    def test_300_particles_keep_moving(self):
        game = game_module.Game()
        rng = np.random.default_rng(21)
        for x, y in rng.uniform(
            (0.3 * config.WIDTH, 0.3 * config.HEIGHT),
            (0.7 * config.WIDTH, 0.7 * config.HEIGHT),
            (300, 2),
        ):
            game.system.add(x, y)

        gyrations = []
        for frame in range(1800):
            game.update()
            if frame % 10 == 0:
                pos = game.system.positions()
                center = pos.mean(axis=0)
                gyrations.append(
                    float(np.sqrt(np.mean(np.sum((pos - center) ** 2, axis=1))))
                )

        pos = game.system.positions()
        vel = game.system.velocities()
        self.assertTrue(np.all(np.isfinite(pos)))
        self.assertTrue(np.all(np.isfinite(vel)))
        self.assertTrue(np.all(pos[:, 0] >= 0.0) and np.all(pos[:, 0] <= config.WIDTH))
        self.assertTrue(np.all(pos[:, 1] >= 0.0) and np.all(pos[:, 1] <= config.HEIGHT))

        # Pure gravity collapses the cluster, but it keeps rebounding instead of staying a point
        self.assertGreater(float(np.mean(gyrations)), 80.0)
        self.assertGreater(float(gyrations[-1]), 50.0)

        speed = np.hypot(vel[:, 0], vel[:, 1])
        self.assertGreater(float(speed.mean()), 50.0, "system has come to rest")

    def test_800_particles_remain_stable(self):
        game = game_module.Game()
        rng = np.random.default_rng(22)
        for x, y in rng.uniform(
            (0.3 * config.WIDTH, 0.3 * config.HEIGHT),
            (0.7 * config.WIDTH, 0.7 * config.HEIGHT),
            (config.MAX_PARTICLES, 2),
        ):
            game.system.add(x, y)
        for _ in range(600):
            game.update()

        pos = game.system.positions()
        vel = game.system.velocities()
        self.assertTrue(np.all(np.isfinite(pos)))
        self.assertTrue(np.all(np.isfinite(vel)))
        self.assertTrue(np.all(pos[:, 0] >= 0.0) and np.all(pos[:, 0] <= config.WIDTH))
        self.assertTrue(np.all(pos[:, 1] >= 0.0) and np.all(pos[:, 1] <= config.HEIGHT))

        center = pos.mean(axis=0)
        gyration = float(np.sqrt(np.mean(np.sum((pos - center) ** 2, axis=1))))
        self.assertGreater(gyration, 50.0, f"cluster collapsed to a point, gyration {gyration:.1f}px")


if __name__ == "__main__":
    unittest.main(verbosity=2)
