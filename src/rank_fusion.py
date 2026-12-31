from dataclasses import dataclass
from .data_models import MinimalSource
import numpy as np


@dataclass
class _RankFusionScore:
    value: np.float32


@dataclass
class RankFusion:
    ranks: list[list[MinimalSource]]

    def __post_init__(self) -> None:
        self._rank: dict[str, tuple[_RankFusionScore, MinimalSource]] = {}

    def compute(self) -> None:
        for rank in self.ranks:
            for pos, source in enumerate(rank):
                key = (
                    f"{source.file_path}:"
                    f"{source.first_character_index}"
                    f"{source.last_character_index}"
                )
                if key not in self._rank:
                    self._rank[key] = (
                        _RankFusionScore(np.float32(0)),
                        source
                    )
                self._rank[key][0].value += np.float32(1 / (60 + pos))

    def get_results(self) -> list[MinimalSource]:
        sources_score_list: list[tuple[np.float32, MinimalSource]] = [
            (item[0].value, item[1])
            for item in (self._rank.values())
        ]
        sorted_list: list[tuple[np.float32, MinimalSource]] = sorted(
            sources_score_list,
            key=lambda tuple: tuple[0],
            reverse=True
        )
        return [
            item[1]
            for item in sorted_list
        ]
