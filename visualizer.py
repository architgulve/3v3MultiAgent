"""
visualizer.py
-------------
Lightweight 2D Pygame renderer for the Basketball3v3 environment.
Completely decoupled from the env — it only reads a state dictionary.

Usage:
    renderer = BasketballVisualizer(court_w=94, court_h=50)
    renderer.draw(env._get_render_state())
    # game loop: call draw() every step
    renderer.close()
"""

from typing import Dict, Optional, Tuple

# ---------------------------------------------------------------------------
# Design constants
# ---------------------------------------------------------------------------

SCREEN_W = 940
SCREEN_H = 500
SIDEBAR_W = 200          # score / info panel on the right
TOTAL_W = SCREEN_W + SIDEBAR_W

# Court colours (NBA hardwood aesthetic)
C_COURT_BG = (210, 180, 140)       # tan wood
C_COURT_LINES = (255, 255, 255)    # white markings
C_THREE_POINT = (255, 255, 255)
C_KEY = (180, 140, 100)            # darker key area

# Team colours
C_TEAM_A = (30, 100, 220)          # blue
C_TEAM_A_DARK = (15, 60, 140)
C_TEAM_B = (200, 40, 40)           # red
C_TEAM_B_DARK = (120, 20, 20)

C_BALL = (240, 120, 20)            # orange
C_BALL_FLIGHT = (255, 200, 50)     # bright yellow when in flight
C_HOOP = (255, 165, 0)             # orange rim
C_HOOP_BOARD = (230, 230, 230)     # backboard

C_BG_SIDEBAR = (30, 30, 40)
C_TEXT = (240, 240, 240)
C_SCORE_A = (100, 160, 255)
C_SCORE_B = (255, 100, 100)

PLAYER_RADIUS = 14
BALL_RADIUS = 8
HOOP_RADIUS = 7
PLAYER_LABEL_OFFSET = (-6, -6)

FPS = 30


class BasketballVisualizer:
    """
    Pygame-based 2D visualizer for the 3v3 basketball environment.

    Parameters
    ----------
    court_w, court_h : float
        Court dimensions in game units (used to compute pixel scale).
    fps : int
        Target frame rate.
    """

    def __init__(self, court_w: float = 94.0, court_h: float = 50.0, fps: int = FPS):
        import pygame  # local import — only loaded when rendering

        self._pg = pygame
        self._pg.init()
        self._pg.display.set_caption("3v3 Basketball — MARL Simulation")

        self._screen = self._pg.display.set_mode((TOTAL_W, SCREEN_H))
        self._clock = self._pg.time.Clock()
        self._fps = fps

        self._court_w = court_w
        self._court_h = court_h
        self._sx = SCREEN_W / court_w   # pixels per game unit (x)
        self._sy = SCREEN_H / court_h   # pixels per game unit (y)

        # Fonts
        self._font_large = self._pg.font.SysFont("monospace", 42, bold=True)
        self._font_med = self._pg.font.SysFont("monospace", 22, bold=True)
        self._font_small = self._pg.font.SysFont("monospace", 14)
        self._font_player = self._pg.font.SysFont("monospace", 12, bold=True)

        self._frame = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def draw(self, state: Dict) -> bool:
        """
        Draw one frame from the given state dict.

        Returns False if the user closed the window, True otherwise.
        """
        for event in self._pg.event.get():
            if event.type == self._pg.QUIT:
                return False
            if event.type == self._pg.KEYDOWN:
                if event.key == self._pg.K_ESCAPE:
                    return False

        self._screen.fill(C_BG_SIDEBAR)

        # --- Court surface ---
        court_surf = self._pg.Surface((SCREEN_W, SCREEN_H))
        self._draw_court(court_surf)
        self._draw_hoops(court_surf, state)
        self._draw_ball(court_surf, state["ball"])
        self._draw_players(court_surf, state["players"])
        self._screen.blit(court_surf, (0, 0))

        # --- Sidebar ---
        self._draw_sidebar(state)

        self._pg.display.flip()
        self._clock.tick(self._fps)
        self._frame += 1
        return True

    def close(self):
        self._pg.quit()

    # ------------------------------------------------------------------
    # Drawing helpers
    # ------------------------------------------------------------------

    def _gu(self, x: float, y: float) -> Tuple[int, int]:
        """Game units → pixel coords."""
        return (int(x * self._sx), int(y * self._sy))

    def _draw_court(self, surf):
        pg = self._pg
        surf.fill(C_COURT_BG)

        W, H = SCREEN_W, SCREEN_H

        # Centre line
        pg.draw.line(surf, C_COURT_LINES, (W // 2, 0), (W // 2, H), 2)

        # Centre circle
        pg.draw.circle(surf, C_COURT_LINES, (W // 2, H // 2), int(6 * self._sy), 2)

        # Key areas (painted rectangles)
        #   NBA key: 16 ft wide, 19 ft long from baseline
        key_half_w = int(8 * self._sy)   # half-width in pixels (8 game units)
        key_len = int(19 * self._sx)     # length from baseline

        # Left key
        key_left_rect = pg.Rect(0, H // 2 - key_half_w, key_len, key_half_w * 2)
        pg.draw.rect(surf, C_KEY, key_left_rect)
        pg.draw.rect(surf, C_COURT_LINES, key_left_rect, 2)

        # Right key
        key_right_rect = pg.Rect(W - key_len, H // 2 - key_half_w, key_len, key_half_w * 2)
        pg.draw.rect(surf, C_KEY, key_right_rect)
        pg.draw.rect(surf, C_COURT_LINES, key_right_rect, 2)

        # Three-point arcs (approximate)
        # Left arc centre = hoop B at (5, 25) game units
        lhx, lhy = self._gu(5, 25)
        radius_3pt = int(23.75 * self._sx)
        # Draw arc from angle -90 to 90 (right semicircle relative to left baseline)
        arc_rect_l = pg.Rect(lhx - radius_3pt, lhy - radius_3pt, radius_3pt * 2, radius_3pt * 2)
        pg.draw.arc(surf, C_THREE_POINT, arc_rect_l, -1.5708, 1.5708, 2)

        # Right arc centre = hoop A at (89, 25)
        rhx, rhy = self._gu(89, 25)
        arc_rect_r = pg.Rect(rhx - radius_3pt, rhy - radius_3pt, radius_3pt * 2, radius_3pt * 2)
        pg.draw.arc(surf, C_THREE_POINT, arc_rect_r, 1.5708, 4.7124, 2)

        # Outer border
        pg.draw.rect(surf, C_COURT_LINES, surf.get_rect(), 3)

    def _draw_hoops(self, surf, state: Dict):
        pg = self._pg

        for hoop_key, colour, board_x_offset in [
            ("hoop_a", C_TEAM_A, -1),   # right side
            ("hoop_b", C_TEAM_B, +1),   # left side
        ]:
            hx, hy = state[hoop_key]
            px, py = self._gu(hx, hy)

            # Backboard
            bx = px + board_x_offset * 10
            pg.draw.line(surf, C_HOOP_BOARD, (bx, py - 15), (bx, py + 15), 4)

            # Rim
            pg.draw.circle(surf, C_HOOP, (px, py), HOOP_RADIUS + 2, 3)
            pg.draw.circle(surf, colour, (px, py), HOOP_RADIUS - 1)

    def _draw_ball(self, surf, ball_state: Dict):
        pg = self._pg
        bx, by = ball_state["pos"]
        px, py = self._gu(bx, by)

        colour = C_BALL_FLIGHT if ball_state["in_flight"] else C_BALL

        # Glow effect when in flight
        if ball_state["in_flight"]:
            glow_surf = self._pg.Surface((40, 40), self._pg.SRCALPHA)
            self._pg.draw.circle(glow_surf, (*colour, 60), (20, 20), 18)
            surf.blit(glow_surf, (px - 20, py - 20))

        pg.draw.circle(surf, colour, (px, py), BALL_RADIUS)
        # Seam lines
        pg.draw.arc(surf, (180, 80, 10),
                    pg.Rect(px - BALL_RADIUS, py - BALL_RADIUS, BALL_RADIUS * 2, BALL_RADIUS * 2),
                    0.5, 2.6, 1)
        pg.draw.arc(surf, (180, 80, 10),
                    pg.Rect(px - BALL_RADIUS, py - BALL_RADIUS, BALL_RADIUS * 2, BALL_RADIUS * 2),
                    3.6, 5.8, 1)

    def _draw_players(self, surf, players: Dict):
        pg = self._pg
        for pid, pdata in players.items():
            px, py = self._gu(*pdata["pos"])
            team = pdata["team"]

            body_colour = C_TEAM_A if team == 0 else C_TEAM_B
            dark_colour = C_TEAM_A_DARK if team == 0 else C_TEAM_B_DARK

            # Shadow
            pg.draw.ellipse(surf, (100, 80, 60),
                            pg.Rect(px - PLAYER_RADIUS, py + PLAYER_RADIUS - 4,
                                    PLAYER_RADIUS * 2, 8))

            # Body circle
            pg.draw.circle(surf, body_colour, (px, py), PLAYER_RADIUS)
            pg.draw.circle(surf, dark_colour, (px, py), PLAYER_RADIUS, 2)

            # Ball indicator ring
            if pdata["has_ball"]:
                pg.draw.circle(surf, C_BALL, (px, py), PLAYER_RADIUS + 4, 3)

            # Player number label
            idx = int(pid.split("_")[-1])
            label = self._font_player.render(str(idx), True, (255, 255, 255))
            surf.blit(label, (px + PLAYER_LABEL_OFFSET[0], py + PLAYER_LABEL_OFFSET[1]))

    def _draw_sidebar(self, state: Dict):
        pg = self._pg
        sx_off = SCREEN_W + 10
        cy = 20

        def txt(text, colour=C_TEXT, font=None, x_off=0):
            nonlocal cy
            f = font or self._font_small
            surf = f.render(text, True, colour)
            self._screen.blit(surf, (sx_off + x_off, cy))
            cy += surf.get_height() + 4

        txt("BASKETBALL", C_TEXT, self._font_med)
        txt("3  v  3  MARL", C_TEXT, self._font_small)
        cy += 10

        # Scores
        score_a, score_b = state["score"]
        txt(f"TEAM  A", C_SCORE_A, self._font_med)
        txt(f"  {score_a:3d}", C_SCORE_A, self._font_large, x_off=20)
        cy += 4
        txt(f"TEAM  B", C_SCORE_B, self._font_med)
        txt(f"  {score_b:3d}", C_SCORE_B, self._font_large, x_off=20)
        cy += 14

        # Step counter
        step = state["step"]
        txt(f"Step: {step:4d}", C_TEXT, self._font_small)

        cy += 10
        # Ball info
        ball = state["ball"]
        owner = ball["owner"] or ("in flight" if ball["in_flight"] else "loose")
        txt(f"Ball: {owner}", C_TEXT, self._font_small)

        cy += 10
        # Legend
        pg.draw.circle(self._screen, C_TEAM_A, (sx_off + 10, cy + 8), 8)
        lbl = self._font_small.render(" Team A (Blue)", True, C_TEXT)
        self._screen.blit(lbl, (sx_off + 22, cy))
        cy += 22

        pg.draw.circle(self._screen, C_TEAM_B, (sx_off + 10, cy + 8), 8)
        lbl = self._font_small.render(" Team B (Red)", True, C_TEXT)
        self._screen.blit(lbl, (sx_off + 22, cy))
        cy += 22

        pg.draw.circle(self._screen, C_BALL, (sx_off + 10, cy + 8), 6)
        lbl = self._font_small.render(" Ball", True, C_TEXT)
        self._screen.blit(lbl, (sx_off + 22, cy))
        cy += 22

        cy += 10
        txt("ESC to quit", (150, 150, 150), self._font_small)