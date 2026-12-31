from bm25s import tokenize, BM25
from typing import Any
from .indexer import AbstractIndexer, Score
from dataclasses import asdict
from ..data_models import MinimalSource


class BM25Indexer(AbstractIndexer):
    def _tokenize(self) -> Any:
        tokens = tokenize([
            item.content
            for item in self._corpus
        ])
        return tokens

    def _save(self, tokens: Any) -> None:
        retriever = BM25()
        retriever.index(tokens)
        retriever.save(self.store_dir, corpus=[
            asdict(item)
            for item in self._corpus
        ])

    def _get_scores(self, query: str, k_candidates: int) -> list[Score]:
        tokens = tokenize(query)
        retriever = BM25.load(self.store_dir)
        documents, scores = retriever.retrieve(tokens, k=k_candidates)
        return [
            Score(doc_id, scores[0][i])
            for i, doc_id in enumerate(documents[0])
        ]

    def _get_sources(self) -> list[MinimalSource]:
        retriever = BM25.load(self.store_dir, load_corpus=True)
        corpus = retriever.corpus
        return [
            MinimalSource(
                file_path=item["file"],
                first_character_index=item["start"],
                last_character_index=item["end"] - 1
            )
            for item in corpus
        ]
