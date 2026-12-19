from dataclasses import dataclass


@dataclass
class Chunk:
	start: int
	end: int

	def __post_init__(self):
		self.size = self.end - self.start
