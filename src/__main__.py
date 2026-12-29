from fire import Fire
from .indexers import BM25Indexer, EmbeddingIndexer
from .chunkers import PythonChunker, MarkdownChunker
from .rerank import Rerank
from pathlib import Path


class Program:
    def __init__(self) -> None:
        self._sparse_indexer = BM25Indexer("data/processed")
        self._dense_indexer = EmbeddingIndexer("data/processed")

    def index(self, max_chunk_size: int = 2000) -> None:
        root = Path("data/raw")
        python_files = root.rglob("*.py")
        doc_files = root.rglob("*.md")

        for file in python_files:
            try:
                python_chunker = PythonChunker(file, max_chunk_size)
                self._sparse_indexer.add_chunks(file, python_chunker.chunks)
                self._dense_indexer.add_chunks(file, python_chunker.chunks)
            except Exception:
                ...

        for file in doc_files:
            try:
                docs_chunker = MarkdownChunker(file, max_chunk_size)
                self._sparse_indexer.add_chunks(file, docs_chunker.chunks)
                self._dense_indexer.add_chunks(file, docs_chunker.chunks)
            except Exception:
                ...
        print("Indexing corpus...")
        self._sparse_indexer.index()
        self._dense_indexer.index()
        print("Corpus was indexed.")

    def search(self, query: str, k: int = 5) -> None:
        dense_results = self._dense_indexer.search(query, k)
        sparse_results = self._sparse_indexer.search(query, k)
        reranker = Rerank(dense_results, sparse_results)
        reranker.compute()
        results = reranker.get_results()
        for result in results:
            start = result.first_character_index
            end = result.last_character_index
            print(
                f"{result.file_path} [{start}:{end}]"
            )


Fire(Program)
