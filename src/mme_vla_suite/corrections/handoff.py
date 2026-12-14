"""When the policy stops and the solver takes over (decided after every executed action chunk)."""
from dataclasses import dataclass
import random

STOPCUBE_MARGIN = 40  # env steps the solver needs to hover before the hold-and-press phase begins


@dataclass
class HandoffPolicy:
    stall_queries: int = 12  # consecutive policy queries without subgoal progress (16 steps each)
    policy_budget: int = 800  # env steps the policy may drive before the solver takes over regardless
    random_rate: float = 0.0  # DAgger style mixing: probability of handing off at a given query anyway


class StallDetector:
    """Feed one observation of the live env per policy query; returns the hand-off reason or None.

    Reasons: "success" / "error" (episode over, nothing to correct), "unrecoverable" (a sticky failure the solver
    cannot undo), "transient_fail" (a recoverable failure flag), "deadline" (StopCube: the press window is about
    to close), "stall", "budget", "random".
    """

    def __init__(self, policy: HandoffPolicy, rng: random.Random | None = None):
        self.policy = policy
        self.rng = rng or random.Random(0)
        self.last_task_index: int | None = None
        self.queries_without_progress = 0

    def update(self, *, task_index: int, policy_steps: int, status: str, sticky_fail: bool = False,
               transient_fail: bool = False, deadline: bool = False) -> str | None:
        if status == "success":
            return "success"
        if status == "error":
            return "error"
        if sticky_fail:
            return "unrecoverable"
        if transient_fail:
            return "transient_fail"
        if deadline:
            return "deadline"
        if self.last_task_index is None or task_index != self.last_task_index:
            self.queries_without_progress = 0
        else:
            self.queries_without_progress += 1
        self.last_task_index = task_index
        if policy_steps >= self.policy.policy_budget:
            return "budget"
        if self.queries_without_progress >= self.policy.stall_queries:
            return "stall"
        if self.policy.random_rate > 0 and self.rng.random() < self.policy.random_rate:
            return "random"
        return None


def stopcube_deadline(elapsed_steps: int, steps_press: float, interval: int, margin: int = STOPCUBE_MARGIN) -> bool:
    """StopCube's press must happen inside its stop window; the solver needs `margin` steps to get there."""
    return elapsed_steps >= steps_press - interval - margin
