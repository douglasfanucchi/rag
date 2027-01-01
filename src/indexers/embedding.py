from sentence_transformers import SentenceTransformer
from .indexer import AbstractIndexer, Score
import numpy as np
from typing import Any
from json import JSONDecoder
from ..data_models import MinimalSource


class EmbeddingIndexer(AbstractIndexer):
    def __post_init__(self) -> None:
        super().__post_init__()
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        try:
            self._model = SentenceTransformer(
                model_name,
                local_files_only=True
            )
        except OSError:
            # Not cached yet: download it once.
            self._model = SentenceTransformer(model_name)
        self._model.max_seq_length = 512

    def _tokenize(self) -> Any:
        tokens = self._model.encode(
            [item.content for item in self._corpus],
            batch_size=32,
            show_progress_bar=True
        )
        return tokens

    def _save(self, tokens: Any) -> None:
        np.save(
            f"{self.store_dir}/embeddings.npy",
            tokens
        )

    def _get_scores(self, query: str, k_candidates: int) -> list[Score]:
        embeddings = np.load(
            f"{self.store_dir}/embeddings.npy"
        )
        query_embedding = self._model.encode(query)
        scores = embeddings @ query_embedding
        return [
            Score(doc_id, scores[doc_id])
            for doc_id in np.argsort(-scores)[:k_candidates]
        ]

    def _get_sources(self) -> list[MinimalSource]:
        items: list[dict] = []
        decoder = JSONDecoder()
        with open(f"{self.store_dir}/corpus.jsonl") as file:
            for line in file:
                items.append(
                    decoder.decode(line)
                )
        return [
            MinimalSource(
                file_path=item["file"],
                first_character_index=item["start"],
                last_character_index=item["end"] - 1
            )
            for item in items
        ]
