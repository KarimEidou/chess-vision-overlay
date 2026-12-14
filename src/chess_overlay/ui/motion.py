"""Elapsed-time easing shared by the overlay and standalone evaluation bars."""
import time


class EvaluationMotion:
    duration = 0.192

    def __init__(self):
        self.reset(0.5)

    def reset(self, value):
        """Discard elapsed time after the display snaps to an evaluation."""
        self.start = self.goal = value
        self.since = 0.0

    def aim(self, current, target):
        if target != self.goal or current == self.goal or self.start == self.goal:
            self.start, self.goal = current, target
            self.since = time.perf_counter()

    def sample(self):
        t = min(1.0, max(0.0, (time.perf_counter() - self.since) / self.duration))
        if t >= 1:
            return self.goal
        return self.start + (self.goal - self.start) * (t*t*(3-2*t))
