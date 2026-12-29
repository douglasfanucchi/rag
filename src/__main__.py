from fire import Fire
from .indexers import BM25Indexer, EmbeddingIndexer
from .chunkers import PythonChunker, MarkdownChunker
from .rerank import Rerank
from pathlib import Path
from .data_models import (
    load_model, RagDataset, StudentSearchResults,
    MinimalSearchResults, MinimalSource
)
from sys import stderr, exit
from tqdm import tqdm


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

    def search_dataset(
        self,
        dataset_path: str,
        k: int,
        save_directory: str
    ) -> None:
        try:
            dataset: RagDataset = load_model(dataset_path, RagDataset)
        except ValueError as e:
            print(e, file=stderr)
            exit(2)
        student_search_results = StudentSearchResults(
            search_results=[],
            k=k
        )
        print("Processing dataset...")
        for question in tqdm(dataset.rag_questions):
            search_result = MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=self._retrieve_minimal_sources(
                    question.question,
                    k=k
                )
            )
            student_search_results.search_results.append(search_result)
        try:
            Path(save_directory).mkdir(parents=True, exist_ok=True)
        except OSError as e:
            print(
                "It was not possible to create the directory "
                f"{save_directory}: {e}"
            )
        try:
            output_file = Path(save_directory) / Path(dataset_path).name
            output_file.write_text(
                student_search_results.model_dump_json(
                    indent=4
                )
            )
        except OSError as e:
            print(
                "It was not possible to write into output directory: "
                f"{e}"
            )
        print("Finished")

    def _retrieve_minimal_sources(
        self,
        query: str,
        k: int
    ) -> list[MinimalSource]:
        dense_results = self._dense_indexer.search(query, k)
        sparse_results = self._sparse_indexer.search(query, k)
        reranker = Rerank(dense_results, sparse_results)
        reranker.compute()
        return reranker.get_results()


Fire(Program)
