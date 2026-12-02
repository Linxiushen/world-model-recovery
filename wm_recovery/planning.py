"""Image-goal CEM using learned dynamics and observable pusher proprioception.

This module intentionally has no environment import or access to object state.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from .precision import predictor_autocast, validate_predictor_precision


def synchronize(device):
    if str(device).startswith("mps"):
        torch.mps.synchronize()
    elif str(device).startswith("cuda"):
        torch.cuda.synchronize()


def prediction_residual(predicted: dict, actual: dict) -> float:
    """Observed one-step mismatch; no simulator truth or intervention labels."""
    return float((predicted["visual"][:, -1:] - actual["visual"][:, -1:]).square().mean().cpu())


@dataclass
class Plan:
    actions: np.ndarray
    predicted: dict
    predicted_cost: float
    model_rollouts: int
    model_calls: int
    elapsed_s: float


class LatentCEM:
    def __init__(self, wm, *, horizon=4, candidates=24, iterations=4,
                 elites=5, batch_size=8, action_limit=.45, proprio_weight=1., seed=0, goal_patch_weight=0., goal_patch_count=32,
                 predictor_precision="fp32"):
        if min(horizon, candidates, iterations, elites, batch_size) < 1 or elites > candidates:
            raise ValueError("invalid planning budget")
        validate_predictor_precision(wm.device, predictor_precision)
        self.wm = wm
        self.predictor_precision = predictor_precision
        self.horizon = horizon
        self.candidates = candidates
        self.iterations = iterations
        self.elites = elites
        self.batch_size = batch_size
        self.action_limit = action_limit
        if not 0 <= goal_patch_weight <= 1 or goal_patch_count < 1:
            raise ValueError("invalid goal patch weighting")
        self.proprio_weight = proprio_weight
        self.goal_patch_weight = goal_patch_weight
        self.goal_patch_count = goal_patch_count
        self.goal_patch_indices = None
        self.goal_patch_scale = 1.
        self.rng = np.random.default_rng(seed)
        self.previous = None

    def forget(self):
        self.previous = None

    def score_candidates(self, observed_latents, past_actions, candidates, goal_latents):
        values, forecasts = [], []
        calls = 0
        with torch.no_grad():
            for begin in range(0, len(candidates), self.batch_size):
                current = candidates[begin:begin+self.batch_size]
                past = np.broadcast_to(past_actions, (len(current), *past_actions.shape[1:]))
                all_actions = np.concatenate([past, current], axis=1)
                with predictor_autocast(self.wm.device, self.predictor_precision):
                    result = self.wm.predict_from_latents(observed_latents, all_actions)
                    scores = self.wm.goal_cost(result, goal_latents, self.proprio_weight)
                    if self.goal_patch_weight:
                        patch_error = (result["visual"][:, -1:] - goal_latents["visual"][:, -1:]).square().mean(-1)[:, 0]
                        focused = patch_error[:, self.goal_patch_indices].mean(-1) * self.goal_patch_scale
                        scores = scores + self.goal_patch_weight * (focused-patch_error.mean(-1))
                values.extend(scores.cpu().tolist())
                forecasts.append({key: value.detach() for key, value in result.items()})
                calls += self.horizon
        return np.asarray(values), forecasts, calls

    def plan(self, observed_latents, past_actions, goal_latents, proprio, goal_proprio) -> Plan:
        """History has T observations and T-1 actually applied action chunks."""
        time_steps = observed_latents["visual"].shape[1]
        if self.goal_patch_weight and self.goal_patch_indices is None:
            # Fixed visible initial-to-goal feature differences; no simulator labels.
            difference = (observed_latents["visual"][:, -1:] - goal_latents["visual"][:, -1:]).square().mean(-1)[0, 0]
            self.goal_patch_indices = difference.topk(min(self.goal_patch_count, difference.numel())).indices
            # Match initial cost magnitude to avoid silently increasing visual vs proprio weight.
            self.goal_patch_scale = (difference.mean() / difference[self.goal_patch_indices].mean().clamp_min(1e-8)).detach()
        past_actions = np.asarray(past_actions, dtype=np.float32).reshape(1, -1, self.wm.frameskip, 2)
        if past_actions.shape[1] != time_steps-1:
            raise ValueError("history/action time alignment mismatch")
        synchronize(self.wm.device)
        started = perf_counter()
        # Warm start uses only observable pusher position, never the object pose.
        direction = (np.asarray(goal_proprio)[:2] - np.asarray(proprio)[:2]) / (100*self.horizon*self.wm.frameskip)
        direct = np.broadcast_to(direction, (self.horizon, self.wm.frameskip, 2)).copy()
        mean = direct if self.previous is None else np.concatenate([self.previous[1:], direct[-1:]])
        mean = np.clip(mean, -self.action_limit, self.action_limit)
        sigma = np.full_like(mean, .20)
        best_score, best_actions, best_forecast = np.inf, None, None
        calls = 0
        for _ in range(self.iterations):
            slow = self.rng.normal(size=(self.candidates, self.horizon, 1, 2))
            fast = self.rng.normal(size=(self.candidates, self.horizon, self.wm.frameskip, 2))
            actions = np.clip(mean + sigma * (.85*slow + .15*fast), -self.action_limit, self.action_limit).astype(np.float32)
            actions[0] = mean
            if self.candidates > 1:
                actions[1] = np.clip(direct, -self.action_limit, self.action_limit)
            if self.candidates > 2:
                actions[2] = 0
            scores, forecasts, count = self.score_candidates(observed_latents, past_actions, actions, goal_latents)
            calls += count
            winner = int(scores.argmin())
            if scores[winner] < best_score:
                best_score = float(scores[winner])
                best_actions = actions[winner].copy()
                batch, offset = divmod(winner, self.batch_size)
                best_forecast = {key: value[offset:offset+1].clone() for key, value in forecasts[batch].items()}
            elites = actions[np.argsort(scores)[:self.elites]]
            mean = elites.mean(axis=0)
            sigma = np.maximum(elites.std(axis=0), .025)
        synchronize(self.wm.device)
        self.previous = best_actions.copy()
        return Plan(best_actions, best_forecast, best_score,
                    self.candidates*self.iterations, calls, perf_counter()-started)
