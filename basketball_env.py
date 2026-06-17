"""
basketball_env.py
-----------------
3v3 Cooperative-Competitive Basketball Simulation
Custom PettingZoo ParallelEnv implementation.

Court layout (all units in "game units"):
  - Court: width=94, height=50  (loosely mapped to NBA court feet)
  - Hoop A (Team A scores here): (89, 25)
  - Hoop B (Team B scores here): ( 5, 25)
  - Players start near their respective hoops.
"""

import math
import random
import functools
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from pettingzoo import ParallelEnv

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COURT_W = 94.0
COURT_H = 50.0

HOOP_A = np.array([89.0, 25.0])   # Team A attacks this hoop (right side)
HOOP_B = np.array([5.0, 25.0])    # Team B attacks this hoop (left side)

PLAYER_SPEED = 2.0          # units per step
BALL_SPEED = 4.0            # units per step when loose / in-flight
POSSESSION_RADIUS = 2.5     # pick-up radius
STEAL_BASE_RADIUS = 3.0     # defender must be within this to attempt steal
STEAL_PROB_MAX = 0.20       # max steal probability (at closest range)

SHOOT_MAX_RANGE = 40.0      # beyond this distance success prob is near 0
SHOOT_BASE_PROB = 0.85      # prob at point-blank; decreases linearly with dist

PASS_SPEED = 8.0            # units per step
MAX_STEPS = 500             # episode length

NUM_PLAYERS_PER_TEAM = 3

# Reward magnitudes (Modified to prevent passive farming)
R_SCORE = 15.0          # Bump up slightly
R_CONCEDE = -15.0       # Match the score penalty
R_PASS_SUCCESS = 0.1    # Drop drastically from 1.0 to 0.1
R_TURNOVER = -2.0       # Make turnovers a bit more punishing
R_BALL_APPROACH = 0.05
R_OUT_OF_BOUNDS = -0.3
R_SHOOT_MISS = -0.2
R_SHOOT_ATTEMPT = 0.0       # neutral — outcome rewards handle the rest

# Action constants
ACT_UP = 0
ACT_DOWN = 1
ACT_LEFT = 2
ACT_RIGHT = 3
ACT_PASS = 4
ACT_SHOOT = 5
N_ACTIONS = 6


# ---------------------------------------------------------------------------
# Helper dataclasses (plain dicts for speed)
# ---------------------------------------------------------------------------

def make_player(agent_id: str, x: float, y: float, team: int) -> Dict:
    return {
        "id": agent_id,
        "team": team,          # 0 = A, 1 = B
        "pos": np.array([x, y], dtype=np.float32),
        "has_ball": False,
    }


def make_ball(x: float, y: float) -> Dict:
    return {
        "pos": np.array([x, y], dtype=np.float32),
        "vel": np.array([0.0, 0.0], dtype=np.float32),  # when loose/in-flight
        "owner": None,          # agent_id string or None
        "in_flight": False,     # True during pass / shot
        "flight_target": None,  # target position np.array
        "flight_type": None,    # "pass" | "shot"
        "flight_receiver": None,# agent_id of intended receiver (pass only)
    }


# ---------------------------------------------------------------------------
# Observation spec
# ---------------------------------------------------------------------------
# Per-agent observation vector (flat):
#   Self pos (2) + self has_ball (1)
#   Teammate 1 pos (2) + has_ball (1)
#   Teammate 2 pos (2) + has_ball (1)
#   Opp 1 pos (2) + has_ball (1)
#   Opp 2 pos (2) + has_ball (1)
#   Opp 3 pos (2) + has_ball (1)
#   Ball pos (2) + ball in flight (1) + ball owner is self (1) + owner is teammate (1)
#   Dist to own attack hoop (1)
#   Dist to defend hoop (1)
#   Step fraction (1)   <- how far through episode we are
#   Total = 3*5 + 3 + 2 + 1 = 15+5+3 = 23 ... let's count carefully:
#
#   self:           3
#   2 teammates:    6
#   3 opponents:    9
#   ball:           5
#   hoop dists:     2
#   step fraction:  1
#   ---------------------
#   TOTAL =        26

OBS_DIM = 26


class Basketball3v3Env(ParallelEnv):
    """
    3v3 Basketball PettingZoo ParallelEnv.

    Parameters
    ----------
    render_mode : str or None
        "human" enables Pygame rendering; None = headless (training).
    seed : int or None
        RNG seed for reproducibility.
    """

    metadata = {
        "render_modes": ["human", None],
        "name": "basketball_3v3_v0",
    }

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __init__(self, render_mode: Optional[str] = None, seed: Optional[int] = None):
        super().__init__()

        self.render_mode = render_mode
        self._seed = seed
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

        # Agent name lists (stable ordering)
        self._team_a_ids = [f"teamA_{i}" for i in range(NUM_PLAYERS_PER_TEAM)]
        self._team_b_ids = [f"teamB_{i}" for i in range(NUM_PLAYERS_PER_TEAM)]
        self.possible_agents: List[str] = self._team_a_ids + self._team_b_ids

        # Gymnasium spaces (same for all agents)
        self._obs_space = spaces.Box(
            low=-1.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self._act_space = spaces.Discrete(N_ACTIONS)

        # Internal state (populated in reset)
        self.agents: List[str] = []
        self._players: Dict[str, Dict] = {}
        self._ball: Dict = {}
        self._step_count: int = 0
        self._score: List[int] = [0, 0]  # [team_A, team_B]
        self._last_touch_team: Optional[int] = None

        # Pygame visualizer (lazy import)
        self._renderer = None

    # ------------------------------------------------------------------
    # PettingZoo API — spaces
    # ------------------------------------------------------------------

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Box:
        return self._obs_space

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Discrete:
        return self._act_space

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict]]:

        if seed is not None:
            self._rng = random.Random(seed)
            self._np_rng = np.random.default_rng(seed)

        self.agents = list(self.possible_agents)
        self._step_count = 0
        self._score = [0, 0]
        self._last_touch_team = None
        
        # --- Shot Clock Tracking ---
        self.shot_clock = 0
        self.current_possession_team = None

        # --- Place players ---
        # Team A: left half, clustered near their defensive hoop
        # Team B: right half
        a_starts = [
            (15.0, 20.0), (15.0, 30.0), (25.0, 25.0)
        ]
        b_starts = [
            (79.0, 20.0), (79.0, 30.0), (69.0, 25.0)
        ]

        self._players = {}
        for i, aid in enumerate(self._team_a_ids):
            x, y = a_starts[i]
            x += self._np_rng.uniform(-1, 1)
            y += self._np_rng.uniform(-1, 1)
            self._players[aid] = make_player(aid, x, y, team=0)

        for i, bid in enumerate(self._team_b_ids):
            x, y = b_starts[i]
            x += self._np_rng.uniform(-1, 1)
            y += self._np_rng.uniform(-1, 1)
            self._players[bid] = make_player(bid, x, y, team=1)

        # Ball starts at centre
        self._ball = make_ball(COURT_W / 2, COURT_H / 2)

        # Give possession to a random team A player to start
        starter = self._rng.choice(self._team_a_ids)
        self._ball["owner"] = starter
        self._players[starter]["has_ball"] = True
        self._ball["pos"] = self._players[starter]["pos"].copy()
        self._last_touch_team = 0

        observations = {a: self._get_obs(a) for a in self.agents}
        infos = {a: {} for a in self.agents}
        return observations, infos

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------

    def step(
        self, actions: Dict[str, int]
    ) -> Tuple[
        Dict[str, np.ndarray],
        Dict[str, float],
        Dict[str, bool],
        Dict[str, bool],
        Dict[str, Dict],
    ]:
        rewards = {a: 0.0 for a in self.agents}
        terminations = {a: False for a in self.agents}
        truncations = {a: False for a in self.agents}
        infos = {a: {} for a in self.agents}

        self._step_count += 1

        # 1. Process movement actions first (for all agents simultaneously)
        for agent_id, action in actions.items():
            if action in (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT):
                self._apply_movement(agent_id, action, rewards)

        # 2. Process ball physics (flight)
        scored_team = self._advance_ball(rewards, actions)

        # 3. Process shoot / pass actions (only for ball carrier)
        owner = self._ball.get("owner")
        if owner and not self._ball["in_flight"]:
            action = actions.get(owner, -1)
            if action == ACT_SHOOT:
                self._attempt_shoot(owner, rewards)
            elif action == ACT_PASS:
                self._attempt_pass(owner, rewards)

        # 4. Possession pickups (loose ball)
        if not self._ball["in_flight"] and self._ball["owner"] is None:
            self._check_pickup(rewards)

        # 5. Steal attempts
        if self._ball["owner"] is not None and not self._ball["in_flight"]:
            self._check_steal(rewards)

        # 6. Ball proximity rewards (encourage chasing loose ball)
        if self._ball["owner"] is None and not self._ball["in_flight"]:
            self._ball_approach_rewards(rewards, actions)

        # 6.5 Shot Clock Mechanics
        owner_id = self._ball.get("owner")
        if owner_id is not None and not self._ball["in_flight"]:
            ball_owner_team = self._players[owner_id]["team"]
            
            # If the same team keeps possession, increment clock
            if ball_owner_team == self.current_possession_team:
                self.shot_clock += 1
            else:
                self.current_possession_team = ball_owner_team
                self.shot_clock = 0
        else:
            # If the ball is loose or in flight, don't tick or reset yet
            pass

        # Violate the 30-step shot clock limit (Adjust threshold as needed)
        if self.shot_clock > 30:
            stalling_team_ids = self._team_a_ids if self.current_possession_team == 0 else self._team_b_ids
            
            # Hit the stalling team hard to ruin their farming strategy
            for a in stalling_team_ids:
                rewards[a] += -5.0  
            
            # Reset ball to center court to break up the local cluster
            self._ball = make_ball(COURT_W / 2, COURT_H / 2)
            self.shot_clock = 0
            self.current_possession_team = None
            
            # Remove ball carrier designations
            for aid in self.possible_agents:
                self._players[aid]["has_ball"] = False
        # 7. Episode end
        if self._step_count >= MAX_STEPS:
            truncations = {a: True for a in self.agents}

        observations = {a: self._get_obs(a) for a in self.agents}

        # Remove done agents (in practice this env keeps all agents until end)
        if all(terminations.values()) or all(truncations.values()):
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    # ------------------------------------------------------------------
    # Observe
    # ------------------------------------------------------------------

    def observe(self, agent: str) -> np.ndarray:
        return self._get_obs(agent)

    # ------------------------------------------------------------------
    # Render
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode != "human":
            return
        if self._renderer is None:
            from visualizer import BasketballVisualizer
            self._renderer = BasketballVisualizer(COURT_W, COURT_H)
        self._renderer.draw(self._get_render_state())

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ------------------------------------------------------------------
    # Internal — observation builder
    # ------------------------------------------------------------------

    def _get_obs(self, agent_id: str) -> np.ndarray:
        """Build a normalised observation vector for the given agent."""
        vec = []
        me = self._players[agent_id]
        my_team = me["team"]

        # Teammates (excluding self) and opponents
        teammates = [
            pid for pid in self.possible_agents
            if self._players[pid]["team"] == my_team and pid != agent_id
        ]
        opponents = [
            pid for pid in self.possible_agents
            if self._players[pid]["team"] != my_team
        ]

        # self
        vec.extend(self._norm_pos(me["pos"]))
        vec.append(1.0 if me["has_ball"] else 0.0)

        # teammates
        for tid in teammates:
            t = self._players[tid]
            vec.extend(self._norm_pos(t["pos"]))
            vec.append(1.0 if t["has_ball"] else 0.0)

        # opponents
        for oid in opponents:
            o = self._players[oid]
            vec.extend(self._norm_pos(o["pos"]))
            vec.append(1.0 if o["has_ball"] else 0.0)

        # ball
        vec.extend(self._norm_pos(self._ball["pos"]))
        vec.append(1.0 if self._ball["in_flight"] else 0.0)
        vec.append(1.0 if self._ball["owner"] == agent_id else 0.0)
        vec.append(
            1.0
            if (
                self._ball["owner"] is not None
                and self._ball["owner"] != agent_id
                and self._players.get(self._ball["owner"], {}).get("team") == my_team
            )
            else 0.0
        )

        # hoop distances (normalised by max diagonal)
        max_dist = math.sqrt(COURT_W ** 2 + COURT_H ** 2)
        attack_hoop = HOOP_A if my_team == 0 else HOOP_B
        defend_hoop = HOOP_B if my_team == 0 else HOOP_A
        vec.append(
            float(np.linalg.norm(me["pos"] - attack_hoop)) / max_dist
        )
        vec.append(
            float(np.linalg.norm(me["pos"] - defend_hoop)) / max_dist
        )

        # step fraction
        vec.append(self._step_count / MAX_STEPS)

        obs = np.array(vec, dtype=np.float32)
        assert obs.shape == (OBS_DIM,), f"Obs shape mismatch: {obs.shape}"
        return obs

    def _norm_pos(self, pos: np.ndarray) -> List[float]:
        """Normalise (x,y) to [-1,1] range."""
        return [
            float((pos[0] / COURT_W) * 2.0 - 1.0),
            float((pos[1] / COURT_H) * 2.0 - 1.0),
        ]

    # ------------------------------------------------------------------
    # Internal — physics helpers
    # ------------------------------------------------------------------

    def _apply_movement(self, agent_id: str, action: int, rewards: Dict):
        p = self._players[agent_id]
        dx, dy = 0.0, 0.0
        if action == ACT_UP:
            dy = -PLAYER_SPEED
        elif action == ACT_DOWN:
            dy = PLAYER_SPEED
        elif action == ACT_LEFT:
            dx = -PLAYER_SPEED
        elif action == ACT_RIGHT:
            dx = PLAYER_SPEED

        new_x = p["pos"][0] + dx
        new_y = p["pos"][1] + dy

        oob = False
        new_x = float(np.clip(new_x, 0.0, COURT_W))
        new_y = float(np.clip(new_y, 0.0, COURT_H))

        # Penalty if actually pushed against wall
        orig = p["pos"].copy()
        if abs(new_x - (orig[0] + dx)) > 0.01 or abs(new_y - (orig[1] + dy)) > 0.01:
            oob = True

        p["pos"][0] = new_x
        p["pos"][1] = new_y

        if oob:
            rewards[agent_id] += R_OUT_OF_BOUNDS

        # If carrying ball, move ball with player
        if p["has_ball"]:
            self._ball["pos"] = p["pos"].copy()

    def _advance_ball(self, rewards: Dict, actions: Dict) -> Optional[int]:
        """Move the ball if it is in flight. Returns scoring team or None."""
        if not self._ball["in_flight"]:
            return None

        ball = self._ball
        target = ball["flight_target"]
        direction = target - ball["pos"]
        dist = float(np.linalg.norm(direction))

        step_dist = min(BALL_SPEED if ball["flight_type"] == "pass" else BALL_SPEED, dist)

        if dist < 0.01:
            # Ball arrived
            self._on_ball_arrive(rewards)
            return None

        direction = direction / dist
        ball["pos"] = ball["pos"] + direction * step_dist

        # Check if arrived this step
        remaining = float(np.linalg.norm(target - ball["pos"]))
        if remaining < 0.5:
            ball["pos"] = target.copy()
            self._on_ball_arrive(rewards)

        return None

    def _on_ball_arrive(self, rewards: Dict):
        ball = self._ball

        if ball["flight_type"] == "shot":
            # Evaluate shot
            hoop = ball["flight_target"]
            dist = float(np.linalg.norm(ball["pos"] - hoop))
            prob = max(0.0, SHOOT_BASE_PROB - (dist / SHOOT_MAX_RANGE))
            # Note: by the time ball arrives at hoop, dist ~0, but we stored
            # the prob in flight_target metadata. We re-compute from origin stored.
            made = self._rng.random() < ball.get("_shot_prob", prob)

            if made:
                scoring_team = ball.get("_shooting_team", 0)
                self._score[scoring_team] += 2
                team_agents = self._team_a_ids if scoring_team == 0 else self._team_b_ids
                opp_agents = self._team_b_ids if scoring_team == 0 else self._team_a_ids
                for a in team_agents:
                    rewards[a] = rewards.get(a, 0) + R_SCORE
                for a in opp_agents:
                    rewards[a] = rewards.get(a, 0) + R_CONCEDE
                # Reset positions after score
                self._reset_after_score(scoring_team)
            else:
                # Miss — ball becomes loose near hoop
                rewards[ball.get("_shooter", self._team_a_ids[0])] += R_SHOOT_MISS
                # Add some randomness to rebound position
                hoop_pos = ball["flight_target"].copy()
                ball["pos"] = hoop_pos + self._np_rng.uniform(-4, 4, size=2).astype(np.float32)
                ball["pos"][0] = float(np.clip(ball["pos"][0], 0, COURT_W))
                ball["pos"][1] = float(np.clip(ball["pos"][1], 0, COURT_H))
                ball["in_flight"] = False
                ball["flight_target"] = None
                ball["flight_type"] = None
                ball["owner"] = None

        elif ball["flight_type"] == "pass":
            receiver_id = ball["flight_receiver"]
            if receiver_id and receiver_id in self._players:
                # Successful pass — give possession
                receiver = self._players[receiver_id]
                ball["owner"] = receiver_id
                ball["in_flight"] = False
                ball["flight_target"] = None
                ball["flight_type"] = None
                ball["flight_receiver"] = None
                receiver["has_ball"] = True
                ball["pos"] = receiver["pos"].copy()

                passer_id = ball.get("_passer")
                if passer_id:
                    passer_team = self._players[passer_id]["team"]
                    team_ids = self._team_a_ids if passer_team == 0 else self._team_b_ids
                    for a in team_ids:
                        rewards[a] = rewards.get(a, 0) + R_PASS_SUCCESS
            else:
                # Receiver no longer valid — loose ball
                ball["in_flight"] = False
                ball["flight_target"] = None
                ball["flight_type"] = None
                ball["owner"] = None

        # Clean temporary metadata
        for k in ["_shot_prob", "_shooting_team", "_shooter", "_passer"]:
            ball.pop(k, None)

    def _attempt_shoot(self, agent_id: str, rewards: Dict):
        p = self._players[agent_id]
        team = p["team"]
        attack_hoop = HOOP_A if team == 0 else HOOP_B

        dist = float(np.linalg.norm(p["pos"] - attack_hoop))
        prob = max(0.0, SHOOT_BASE_PROB - (dist / SHOOT_MAX_RANGE))

        # Release ball
        p["has_ball"] = False
        ball = self._ball
        ball["owner"] = None
        ball["in_flight"] = True
        ball["flight_type"] = "shot"
        ball["flight_target"] = attack_hoop.copy()
        ball["flight_receiver"] = None
        ball["_shot_prob"] = prob
        ball["_shooting_team"] = team
        ball["_shooter"] = agent_id

        self._last_touch_team = team
        # Reset shot clock upon release
        self.shot_clock = 0
        self.current_possession_team = team

    def _attempt_pass(self, agent_id: str, rewards: Dict):
        p = self._players[agent_id]
        team = p["team"]
        teammates = [
            pid for pid in (self._team_a_ids if team == 0 else self._team_b_ids)
            if pid != agent_id
        ]
        if not teammates:
            return

        # Find closest teammate
        closest = min(
            teammates,
            key=lambda tid: float(np.linalg.norm(p["pos"] - self._players[tid]["pos"])),
        )
        receiver = self._players[closest]

        # Intercept check — if an opponent is between passer and receiver, turnover risk
        opp_team = self._team_b_ids if team == 0 else self._team_a_ids
        intercepted = False
        pass_vec = receiver["pos"] - p["pos"]
        pass_len = float(np.linalg.norm(pass_vec))

        for oid in opp_team:
            o = self._players[oid]
            if pass_len > 0.1:
                t = float(np.dot(o["pos"] - p["pos"], pass_vec)) / (pass_len ** 2)
                t = max(0.0, min(1.0, t))
                closest_pt = p["pos"] + t * pass_vec
                intercept_dist = float(np.linalg.norm(o["pos"] - closest_pt))
                if intercept_dist < STEAL_BASE_RADIUS:
                    # Turnover!
                    intercepted = True
                    # Give ball to this opponent
                    p["has_ball"] = False
                    o["has_ball"] = True
                    self._ball["owner"] = oid
                    self._ball["pos"] = o["pos"].copy()
                    self._ball["in_flight"] = False
                    self._last_touch_team = team

                    team_ids = self._team_a_ids if team == 0 else self._team_b_ids
                    opp_ids = self._team_b_ids if team == 0 else self._team_a_ids
                    for a in team_ids:
                        rewards[a] = rewards.get(a, 0) + R_TURNOVER
                    for a in opp_ids:
                        rewards[a] = rewards.get(a, 0) + abs(R_TURNOVER) * 0.5
                    break

        if not intercepted:
            p["has_ball"] = False
            self._ball["owner"] = None
            self._ball["in_flight"] = True
            self._ball["flight_type"] = "pass"
            self._ball["flight_target"] = receiver["pos"].copy()
            self._ball["flight_receiver"] = closest
            self._ball["_passer"] = agent_id
            self._last_touch_team = team

    def _check_pickup(self, rewards: Dict):
        ball_pos = self._ball["pos"]
        closest_agent = None
        closest_dist = float("inf")

        for aid in self.possible_agents:
            p = self._players[aid]
            d = float(np.linalg.norm(p["pos"] - ball_pos))
            if d < closest_dist:
                closest_dist = d
                closest_agent = aid

        if closest_dist <= POSSESSION_RADIUS and closest_agent:
            self._ball["owner"] = closest_agent
            self._players[closest_agent]["has_ball"] = True
            self._ball["pos"] = self._players[closest_agent]["pos"].copy()
            self._last_touch_team = self._players[closest_agent]["team"]

    def _check_steal(self, rewards: Dict):
        owner_id = self._ball["owner"]
        if owner_id is None:
            return
        owner = self._players[owner_id]
        owner_team = owner["team"]
        defenders = [
            pid for pid in self.possible_agents
            if self._players[pid]["team"] != owner_team
        ]

        for def_id in defenders:
            d = self._players[def_id]
            dist = float(np.linalg.norm(d["pos"] - owner["pos"]))
            if dist < STEAL_BASE_RADIUS:
                steal_prob = STEAL_PROB_MAX * (1.0 - dist / STEAL_BASE_RADIUS)
                if self._rng.random() < steal_prob:
                    # Steal!
                    owner["has_ball"] = False
                    d["has_ball"] = True
                    self._ball["owner"] = def_id
                    self._ball["pos"] = d["pos"].copy()
                    self._last_touch_team = d["team"]

                    # Rewards
                    team_ids = self._team_a_ids if owner_team == 0 else self._team_b_ids
                    opp_ids = self._team_b_ids if owner_team == 0 else self._team_a_ids
                    for a in team_ids:
                        rewards[a] = rewards.get(a, 0) + R_TURNOVER
                    for a in opp_ids:
                        rewards[a] = rewards.get(a, 0) + abs(R_TURNOVER) * 0.5
                    return  # only one steal per step

    def _ball_approach_rewards(self, rewards: Dict, actions: Dict):
        """Small shaped reward for moving toward a loose ball."""
        ball_pos = self._ball["pos"]
        for aid in self.possible_agents:
            p = self._players[aid]
            action = actions.get(aid, -1)
            if action in (ACT_UP, ACT_DOWN, ACT_LEFT, ACT_RIGHT):
                dx, dy = 0.0, 0.0
                if action == ACT_UP:
                    dy = -PLAYER_SPEED
                elif action == ACT_DOWN:
                    dy = PLAYER_SPEED
                elif action == ACT_LEFT:
                    dx = -PLAYER_SPEED
                elif action == ACT_RIGHT:
                    dx = PLAYER_SPEED

                prev_pos = p["pos"] - np.array([dx, dy], dtype=np.float32)
                prev_dist = float(np.linalg.norm(prev_pos - ball_pos))
                curr_dist = float(np.linalg.norm(p["pos"] - ball_pos))
                if curr_dist < prev_dist:
                    rewards[aid] = rewards.get(aid, 0) + R_BALL_APPROACH

    def _reset_after_score(self, scoring_team: int):
        """Reset player/ball positions after a basket."""
        # Team A starts from left, Team B from right
        a_starts = [(15.0, 20.0), (15.0, 30.0), (25.0, 25.0)]
        b_starts = [(79.0, 20.0), (79.0, 30.0), (69.0, 25.0)]

        for i, aid in enumerate(self._team_a_ids):
            x, y = a_starts[i]
            self._players[aid]["pos"] = np.array(
                [x + self._np_rng.uniform(-1, 1), y + self._np_rng.uniform(-1, 1)],
                dtype=np.float32,
            )
            self._players[aid]["has_ball"] = False

        for i, bid in enumerate(self._team_b_ids):
            x, y = b_starts[i]
            self._players[bid]["pos"] = np.array(
                [x + self._np_rng.uniform(-1, 1), y + self._np_rng.uniform(-1, 1)],
                dtype=np.float32,
            )
            self._players[bid]["has_ball"] = False

        # Ball goes to non-scoring team
        self._ball = make_ball(COURT_W / 2, COURT_H / 2)
        opponent_team_ids = self._team_b_ids if scoring_team == 0 else self._team_a_ids
        inbounder = self._rng.choice(opponent_team_ids)
        self._ball["owner"] = inbounder
        self._players[inbounder]["has_ball"] = True
        self._ball["pos"] = self._players[inbounder]["pos"].copy()
        self._last_touch_team = 1 - scoring_team

    # ------------------------------------------------------------------
    # Render state (for Pygame layer)
    # ------------------------------------------------------------------

    def _get_render_state(self) -> Dict:
        return {
            "court_w": COURT_W,
            "court_h": COURT_H,
            "hoop_a": HOOP_A.tolist(),
            "hoop_b": HOOP_B.tolist(),
            "players": {
                aid: {
                    "pos": self._players[aid]["pos"].tolist(),
                    "team": self._players[aid]["team"],
                    "has_ball": self._players[aid]["has_ball"],
                    "id": aid,
                }
                for aid in self.possible_agents
            },
            "ball": {
                "pos": self._ball["pos"].tolist(),
                "in_flight": self._ball["in_flight"],
                "owner": self._ball["owner"],
            },
            "score": list(self._score),
            "step": self._step_count,
        }

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @property
    def score(self) -> List[int]:
        return list(self._score)

    def state(self) -> np.ndarray:
        """Global state vector (concatenation of all agent observations)."""
        obs_list = [self._get_obs(a) for a in self.possible_agents]
        return np.concatenate(obs_list)