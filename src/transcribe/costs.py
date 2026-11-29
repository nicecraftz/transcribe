"""Adding up what the API calls of a run cost, as reported by OpenRouter."""

from __future__ import annotations

import threading


class Costs:
    """A running total of API call costs. Safe to add to from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.known = 0.0  # sum of the costs that were reported
        self.unknown = 0  # calls whose response carried no cost

    def add(self, cost: float | None) -> None:
        with self._lock:
            self.calls += 1
            if cost is None:
                self.unknown += 1
            else:
                self.known += cost

    def add_all(self, other: Costs) -> None:
        with self._lock:
            self.calls += other.calls
            self.known += other.known
            self.unknown += other.unknown

    def describe(self) -> str:
        """`$0.0123`, `≥ $0.0123 (2 calls without cost info)` or `unknown (…)`. Never a misleading $0."""
        if not self.unknown:
            return f"${self.known:.4f}"
        missing = f"{self.unknown} call{'s' if self.unknown > 1 else ''} without cost info"
        if self.unknown == self.calls:
            return f"unknown ({missing})"
        return f"≥ ${self.known:.4f} ({missing})"
