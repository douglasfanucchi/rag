from dataclasses import dataclass


@dataclass
class Chunk:
	start: int
	end: int
	file: str

	def __post_init__(self):
		self.size = self.end - self.start
