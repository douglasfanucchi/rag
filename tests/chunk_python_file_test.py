from pathlib import Path
from textwrap import dedent
from chunkers import Chunk, PythonChunker

class TestChunkPythonFile:
    def test_should_get_function_definition_in_the_whole_chunk(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent("""
            def add(a: int, b: int) -> int:
                return a + b
        """).strip())
        chunker = PythonChunker(
            file,
            max_chunk_size=100
        )

        assert isinstance(chunker.chunks[0], Chunk)
        assert len(chunker.chunks) == 1
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 48
        assert chunker.chunks[0].size == 48

    def test_should_get_decorator_in_the_same_chunk_as_the_function_it_decorates(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent("""
            @cache
            def fibonacci(n: int) -> int:
                if n < 2:
                    return n
                return fibonacci(n - 1) + fibonacci(n - 2)
        """).strip())
        chunker = PythonChunker(file, 500)

        assert len(chunker.chunks) == 1
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 114
        assert chunker.chunks[0].size == 114

    def test_should_get_comments_in_the_same_chunk_as_the_function_definition(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent("""
            # Hello World
            def add(a: int, b: int) -> int:
                return a + b
        """).strip())
        chunker = PythonChunker(file, 100)

        assert len(chunker.chunks) == 1
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 62
        assert chunker.chunks[0].size == 62

    def test_should_get_functions_in_separate_chunks_when_max_chunk_size_would_be_overflowed(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent("""
            def add(a: int, b: int) -> int:
                return a + b

            def multiply(a: int, b: int) -> int:
                return a * b
        """).strip())
        chunker = PythonChunker(file, 55)

        assert len(chunker.chunks) == 2
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 50
        assert chunker.chunks[0].size == 50
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 50
        assert chunker.chunks[1].end == 103
        assert chunker.chunks[1].size == 53

    def test_should_get_functions_in_the_same_chunk_when_max_chunk_size_allows(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent("""
            def add(a: int, b: int) -> int:
                return a + b

            def multiply(a: int, b: int) -> int:
                return a * b
        """).strip())
        chunker = PythonChunker(file, 103)

        assert len(chunker.chunks) == 1
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 103
        assert chunker.chunks[0].size == 103

    def test_should_get_two_functions_in_one_chunk_and_the_third_separated(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent("""
            def add(a: int, b: int) -> int:
                return a + b

            def multiply(a: int, b: int) -> int:
                return a * b

            def divide(a: int, b: int) -> double:
                return a / b
        """).strip())
        chunker = PythonChunker(file, 105)

        assert len(chunker.chunks) == 2
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 105
        assert chunker.chunks[0].size == 105
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 105
        assert chunker.chunks[1].end == 159
        assert chunker.chunks[1].size == 54

    def test_should_put_function_body_into_separate_chunks_when_it_overflows_max_chunk_size(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent('''
            def test_should_get_two_functions_in_one_chunk_and_the_third_separated(
                    self,
                    tmp_path: Path
                ):
                    file = tmp_path / "code.py"
                    file.write_text(dedent("""
                        def add(a: int, b: int) -> int:
                            return a + b
            
                        def multiply(a: int, b: int) -> int:
                            return a * b
            
                        def divide(a: int, b: int) -> double:
                            return a / b
                    """).strip())
                    chunker = PythonChunker(file, 105)
            
                    assert len(chunker.chunks) == 2
                    assert chunker.chunks[0].start == 0
                    assert chunker.chunks[0].end == 105
                    assert chunker.chunks[0].size == 105
                    assert chunker.chunks[1].start == 105
                    assert chunker.chunks[1].end == 159
                    assert chunker.chunks[1].size == 54
        ''').strip())
        chunker = PythonChunker(file, 500)

        assert len(chunker.chunks) == 2
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 485
        assert chunker.chunks[0].size == 485
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 485
        assert chunker.chunks[1].end == 791
        assert chunker.chunks[1].size == 306

    def test_should_chunk_statement_that_are_not_class_or_func_defition_by_lines(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        code = dedent(
            """
                try:
                    print("hello world")
                except:
                    ...
            """
        ).strip()
        file.write_text(code)
        chunker = PythonChunker(file, 30)

        print(code[chunker.chunks[1].start:chunker.chunks[1].end])

        assert len(chunker.chunks) == 2
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 30
        assert chunker.chunks[0].size == 30
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 30
        assert chunker.chunks[1].end == 45
        assert chunker.chunks[1].size == 15

    def test_should_not_ignore_chunk_that_precedes_a_single_statement_with_overflow(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "code.py"
        file.write_text(dedent(
            """
                print("hello world")

                def add(a: int, b: int) -> int:
                    return a + b
            """
        ).strip())
        chunker = PythonChunker(file, 45)

        assert len(chunker.chunks) == 3
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 22
        assert chunker.chunks[0].size == 22
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 22
        assert chunker.chunks[1].end == 54
        assert chunker.chunks[1].size == 32
        assert chunker.chunks[2].file == str(file)
        assert chunker.chunks[2].start == 54
        assert chunker.chunks[2].end == 70
        assert chunker.chunks[2].size == 16
