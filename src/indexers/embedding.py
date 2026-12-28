from sentence_transformers import SentenceTransformer
from dataclasses import dataclass
from .indexer import AbstractIndexer, Score, CorpusItem
import numpy as np
from typing import Any
from json import JSONDecoder


class EmbeddingIndexer(AbstractIndexer):
    def __post_init__(self) -> None:
        super().__post_init__()
        self._model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def _tokenize(self) -> Any:
        tokens = self._model.encode([
            item.content
            for item in self._corpus
        ])
        return tokens

    def _save(self, tokens: Any) -> None:
        np.save(
            f"{self.store_dir}/embeddings.npy",
            tokens
        )

    def _get_scores(self, query: str) -> list[Score]:
        embeddings = np.load(
            f"{self.store_dir}/embeddings.npy"
        )
        query_embedding = self._model.encode(query)
        scores = embeddings @ query_embedding
        return [
            Score(doc_id, score)
            for doc_id, score in enumerate(scores)
        ]

    def _get_corpus_items(self) -> list[CorpusItem]:
        items: list[dict] = []
        decoder = JSONDecoder()
        with open(f"{self.store_dir}/corpus.jsonl") as file:
            for line in file:
                items.append(
                    decoder.decode(line)
                )
        return [
            CorpusItem(
                item["id"],
                item["file"],
                item["content"],
                item["start"],
                item["end"]
            )
            for item in items
        ]
