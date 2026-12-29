from pydantic import BaseModel


class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int

    def __eq__(self, value: "MinimalSource") -> bool:
        return (
            value.file_path == self.file_path and
            value.first_character_index == self.first_character_index and
            value.first_character_index == self.last_character_index
        )
