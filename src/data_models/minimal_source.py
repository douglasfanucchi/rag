from pydantic import BaseModel
from typing import Any


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int

    def __eq__(self, value: Any) -> bool:
        if not isinstance(value, MinimalSource):
            return False
        return (
            value.file_path == self.file_path and
            value.first_character_index == self.first_character_index and
            value.last_character_index == self.last_character_index
        )

    def overlaps(self, source: "MinimalSource") -> bool:
        if self.file_path != source.file_path:
            return False
        union = (
            min(
                self.first_character_index,
                source.first_character_index
            ),
            max(
                self.last_character_index,
                source.last_character_index
            )
        )
        intersection = (
            max(
                self.first_character_index,
                source.first_character_index
            ),
            min(
                self.last_character_index,
                source.last_character_index
            )
        )
        i = max(0, intersection[1] - intersection[0])
        u = union[1] - union[0]
        if u == 0:
            return False
        return i / u > 0.05
