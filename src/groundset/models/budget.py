class MaxCallsReached(Exception):
    """The run used all of max_calls model calls. Partial outputs are kept; run again to resume."""


class CallBudget:
    """Counts model calls across every client of one invocation. No limit when `limit` is None."""

    def __init__(self, limit: int | None) -> None:
        self._limit = limit
        self.used = 0

    def spend(self) -> None:
        if self._limit is not None and self.used >= self._limit:
            raise MaxCallsReached(
                f"Reached max_calls ({self._limit}) after {self.used} model calls. "
                "Partial outputs are kept. Run the same command again to resume; the budget "
                "restarts. To change the limit, edit max_calls in the run directory's "
                "config.yaml, which a resume reads."
            )
        self.used += 1
