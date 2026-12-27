from ..chunkers import Chunk
from dataclasses import dataclass
from pathlib import Path
from bm25s import tokenize, BM25
import numpy as np
from typing import Any


@dataclass
class CorpusItem:
    id: int
    file: str
    content: str
    start: int
    end: int


@dataclass
class BM25Indexer:
    storage_dir: str

    def __post_init__(self) -> None:
        self._corpus: list[CorpusItem] = []
        self._doc_id = 0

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
                    content[chunk.start:chunk.end],
                    chunk.start,
                    chunk.end
                )
            )
            self._doc_id += 1

    def index(self) -> None:
        tokens = tokenize([
            corpus_item.content for corpus_item in self._corpus
        ])
        retriever = BM25()
        retriever.index(tokens)
        retriever.save(self.storage_dir, corpus=[
            {
                "id": corpus_item.id,
                "path": corpus_item.file,
                "start": corpus_item.start,
                "end": corpus_item.end,
            } for corpus_item in self._corpus
        ])

    def search(self, query: str, k: int) -> list[dict[Any, Any]]:
        tokens = tokenize(query)
        retriever = BM25.load(self.storage_dir, load_corpus=True)
        documents, scores = retriever.retrieve(tokens, k=k)
        scores = np.array(scores[0])
        documents = [
            dict(item)
            for item in documents[0]
        ]
        indexes = [
            index
            for index in scores.argsort()[::-1][:k] if scores[index] > 0
        ]
        return [
            documents[i] for i in indexes
        ]
