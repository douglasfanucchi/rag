from fire import Fire
from .indexers import BM25Indexer, EmbeddingIndexer
from .chunkers import PythonChunker, MarkdownChunker
from .rank_fusion import RankFusion
from pathlib import Path
from .data_models import (
    load_model, RagDataset, StudentSearchResults,
    MinimalSearchResults, MinimalSource
)
from sys import stderr, exit
from tqdm import tqdm
from .answer_llm import AnswerLLM


class Program:
    def __init__(self) -> None:
        self._sparse_indexer = BM25Indexer("data/processed")
        self._dense_indexer = EmbeddingIndexer("data/processed")

    def index(self, max_chunk_size: int = 2000) -> None:
        root = Path("data/raw")
        python_files = root.rglob("*.py")
        doc_files = [
            f for f in root.rglob("*") if f.suffix in {".md", ".txt"}
        ]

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

    def search(self, query: str, k: int = 5, hybrid: bool = False) -> None:
        if k < 0:
            print("Error: k must be a positive number.", file=stderr)
            exit(2)
        results = self._retrieve_minimal_sources(query, k, hybrid)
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
        save_directory: str,
        hybrid: bool = False
    ) -> None:
        if k < 0:
            print("Error: k must be a positive number.", file=stderr)
            exit(2)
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
                    k=k,
                    hybrid=hybrid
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

    def answer(self, query: str, k: int, hybrid: bool = False) -> None:
        sources = self._retrieve_minimal_sources(
            query,
            k,
            hybrid
        )
        if not sources:
            print("There is no source available to answer that question.")
        llm = AnswerLLM()
        print("Generating answer...")
        print(llm.answer(query, sources))

    def evaluate(
        self,
        student_search_results_path: str,
        dataset_path: str
    ) -> None:
        try:
            student_search_results: StudentSearchResults = load_model(
                student_search_results_path,
                StudentSearchResults
            )
        except ValueError as e:
            print(
                f"It was not possible to parse search results file: {e}",
                file=stderr
            )
            exit(2)

        try:
            dataset: RagDataset = load_model(
                dataset_path,
                RagDataset
            )
        except ValueError as e:
            print(
                f"It was not possible to parse dataset file: {e}"
            )
            exit(2)

        total_score = float(0)
        for i, question in enumerate(dataset.rag_questions):
            search_result = student_search_results.search_results[i]
            retrieved_sources = search_result.retrieved_sources
            if len(question.sources) == 0 or len(retrieved_sources) == 0:
                continue
            matching_sources = [
                source
                for source in question.sources
                if any([
                    retrieved.overlaps(source)
                    for retrieved in retrieved_sources
                ])
            ]
            total_score += len(matching_sources) / len(question.sources)
        total_score /= len(dataset.rag_questions)
        print(f"Recall@k - {total_score:.2f}")

    def _retrieve_minimal_sources(
        self,
        query: str,
        k: int,
        hybrid: bool
    ) -> list[MinimalSource]:
        sparse_results = self._sparse_indexer.search(query, k)
        if not hybrid:
            return sparse_results[:k]
        dense_results = self._dense_indexer.search(query, k)
        reranker = RankFusion([dense_results, sparse_results])
        reranker.compute()
        return reranker.get_results()[:k]


Fire(Program)
