from dataclasses import dataclass


@dataclass
class Chunk:
    start: int
    end: int
    file: str

    def __post_init__(self) -> None:
        self.size = self.end - self.start
