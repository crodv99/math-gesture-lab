"""Generation IDs prevent stale background results from replacing newer state."""


class GenerationTracker:
    def __init__(self) -> None:
        self._generation = 0

    def next(self) -> int:
        self._generation += 1
        return self._generation

    def is_current(self, generation: int) -> bool:
        return generation == self._generation
