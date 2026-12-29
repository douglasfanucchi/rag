from dataclasses import dataclass
from .data_models import MinimalSource
import numpy as np


@dataclass
class Rerank:
    first_results: list[MinimalSource]
    second_results: list[MinimalSource]

    def __post_init__(self) -> None:
        self._k = 60
        self._rank: list[tuple[np.float32, MinimalSource]] = []
        if len(self.second_results) > len(self.first_results):
            tmp = self.first_results
            self.first_results = self.second_results
            self.second_results = tmp

    def compute(self) -> None:
        for position, source in enumerate(self.first_results):
            matching_position: int = self._find_matching_position(
                source,
                self.second_results
            )
            first_score = np.float32(1 / (self._k + position + 1))
            second_score = np.float32(0)
            if matching_position:
                second_score = np.float32(1 / (self._k + matching_position))
            final_score = first_score + second_score
            self._rank.append((final_score, source))

    def get_results(self) -> list[MinimalSource]:
        sorted_sources: list[tuple[np.float32, MinimalSource]] = sorted(
            self._rank,
            key=lambda item: item[0],
            reverse=True
        )
        return [
            item[1]
            for item in sorted_sources
        ]

    def _find_matching_position(
        self,
        needle: MinimalSource,
        haystack: list[MinimalSource]
    ) -> int:
        for i, item in enumerate(haystack):
            if item == needle:
                return i + 1
        return 0
