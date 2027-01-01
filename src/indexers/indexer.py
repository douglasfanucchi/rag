from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from ..chunkers import Chunk
from pathlib import Path
from typing import Any
from ..data_models import MinimalSource


@dataclass
class CorpusItem:
    id: int
    file: str
    content: str
    start: int
    end: int


@dataclass
class Score:
    doc_id: int
    score: float


@dataclass
class AbstractIndexer(ABC):
    store_dir: str
    _corpus: list[CorpusItem] = field(default_factory=list)
    _doc_id: int = field(default=0)

    def __post_init__(self) -> None:
        ...

    def add_chunks(
        self,
        file: Path,
        chunks: list[Chunk]
    ) -> None:
        content = file.read_text()
        file_path = str(file)
        for chunk in chunks:
            self._corpus.append(
                CorpusItem(
                    self._doc_id,
                    file_path,
                    (
                        f"file: {str(file)}\n\n"
                        f"{content[chunk.start:chunk.end]}"
                    ),
                    chunk.start,
                    chunk.end
                )
            )
            self._doc_id += 1

    def index(self) -> None:
        tokens = self._tokenize()
        self._save(tokens)

    def search(self, query: str, k: int) -> list[MinimalSource]:
        corpus_items = self._get_sources()
        scores = self._get_scores(query, k)
        sorted_scores = sorted(
            scores,
            key=lambda item: item.score,
            reverse=True
        )
        return [
            corpus_items[item.doc_id]
            for item in sorted_scores[:k] if item.score > 0
        ]

    @abstractmethod
    def _tokenize(self) -> Any:
        ...

    @abstractmethod
    def _save(self, tokens: Any) -> None:
        ...

    @abstractmethod
    def _get_scores(self, query: str, k_candidates: int) -> list[Score]:
        ...

    @abstractmethod
    def _get_sources(self) -> list[MinimalSource]:
        ...
