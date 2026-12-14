"""One scheduling domain per engine generation; independent of binding epochs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class StepEpoch:
    generation: str
    number: int

    def __post_init__(self):
        if not isinstance(self.generation, str) or not self.generation or type(self.number) is not int or self.number < 0:
            raise ValueError("invalid execution step epoch")

    def next(self):
        return StepEpoch(self.generation, self.number + 1)

    def require(self, received):
        if not isinstance(received, StepEpoch) or type(received.number) is not int or self != received:
            raise RuntimeError("execution step epoch mismatch")
