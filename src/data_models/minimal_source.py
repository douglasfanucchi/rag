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
