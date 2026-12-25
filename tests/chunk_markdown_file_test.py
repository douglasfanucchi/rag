from pathlib import Path
from chunkers import MarkdownChunker
from textwrap import dedent
from operator import attrgetter


class TestChunkMarkdownFile:
    def test_should_create_a_single_chunk_when_section_fits_into_max_chunk_size(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "file.md"
        file.write_text(dedent(
            """
            # Title
            This is a simple section from a markdown file.
            """
        ).strip())

        chunker = MarkdownChunker(file, 60)
        start, end, size = attrgetter("start", "end", "size")(chunker.chunks[0])

        assert start == 0
        assert end == 54
        assert size == 54
        assert chunker.chunks[0].file == str(file)
        assert file.read_text()[start:end] == dedent("""
        # Title
        This is a simple section from a markdown file.
        """).strip()

    def test_should_create_two_different_chunks_when_two_sections_overflows_max_chunk_size(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "file.md"
        file.write_text(dedent(
            """
            # Title
            This is a simple section from a markdown file.

            # Title
            This is another simple section from a markdown file.
            """
        ).strip())

        chunker = MarkdownChunker(file, 70)

        assert len(chunker.chunks) == 2
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 56
        assert chunker.chunks[0].size == 56
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 56
        assert chunker.chunks[1].end == 116
        assert chunker.chunks[1].size == 60

    def test_should_keep_two_different_sections_in_the_same_chunk_when_max_chunk_size_allows(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "file.md"
        file.write_text(dedent(
            """
            # Title
            This is a simple section from a markdown file.

            # Title
            This is another simple section from a markdown file.
            """
        ).strip())

        chunker = MarkdownChunker(file, 120)

        assert len(chunker.chunks) == 1
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 116
        assert chunker.chunks[0].size == 116

    def test_should_break_subsections_in_chunks_when_it_overflows_max_chunk_size(
            self,
            tmp_path: Path
        ):
            file = tmp_path / "file.md"
            file.write_text(dedent(
                """
                # Title
                This is a text that goes before the subsection.
                It just have to be large enough so my test works as expected.

                ## Subsection
                Here we have a subsection

                # Title 2
                Another separated section
                """
            ).strip())

            chunker = MarkdownChunker(file, 120)

            assert len(chunker.chunks) == 3
            assert chunker.chunks[0].file == str(file)
            assert chunker.chunks[0].start == 0
            assert chunker.chunks[0].end == 119
            assert chunker.chunks[0].size == 119
            assert chunker.chunks[1].file == str(file)
            assert chunker.chunks[1].start == 119
            assert chunker.chunks[1].end == 160
            assert chunker.chunks[1].size == 41
            assert chunker.chunks[2].file == str(file)
            assert chunker.chunks[2].start == 160
            assert chunker.chunks[2].end == 195
            assert chunker.chunks[2].size == 35

    def test_should_break_line_into_word_chunks_when_it_overflows_max_chunk_size(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "file.md"
        file.write_text(dedent(
            """
            Hello world.
            Hello world.
            """
        ).strip())

        chunker = MarkdownChunker(file, 7)

        assert len(chunker.chunks) == 4
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 6
        assert chunker.chunks[0].size == 6
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 6
        assert chunker.chunks[1].end == 13
        assert chunker.chunks[1].size == 7
        assert chunker.chunks[2].file == str(file)
        assert chunker.chunks[2].start == 13
        assert chunker.chunks[2].end == 19
        assert chunker.chunks[2].size == 6
        assert chunker.chunks[3].file == str(file)
        assert chunker.chunks[3].start == 19
        assert chunker.chunks[3].end == 25
        assert chunker.chunks[3].size == 6

    def test_should_chunk_file_with_only_one_big_section_that_overflows_max_chunk_size(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "file.md"
        file.write_text(dedent(
            """
            # Lobe Chat

            [Lobe Chat](https://github.com/lobehub/lobe-chat) is an open-source, modern-design ChatGPT/LLMs UI/Framework.

            Supports speech-synthesis, multi-modal, and extensible (function call) plugin system.

            One-click FREE deployment of your private OpenAI ChatGPT/Claude/Gemini/Groq/Ollama chat application.

            It supports vLLM as a AI model provider to efficiently serve large language models.

            For details, see the tutorial [Using vLLM in LobeChat](https://lobehub.com/docs/usage/providers/vllm).
            """
        ).strip())

        chunker = MarkdownChunker(file, 200)

        assert len(chunker.chunks) == 3
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 124
        assert chunker.chunks[0].size == 124
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 124
        assert chunker.chunks[1].end == 313
        assert chunker.chunks[1].size == 189
        assert chunker.chunks[2].file == str(file)
        assert chunker.chunks[2].start == 313
        assert chunker.chunks[2].end == 500
        assert chunker.chunks[2].size == 187

    def test_should_not_split_subsection_when_it_is_not_needed(
        self,
        tmp_path: Path
    ):
        file = tmp_path / "file.md"
        file.write_text(dedent(
            """
            # Title

            ## Subsection

            A simple text for our subsection just to have stuff to test.
            Lorem ipsum dolor sit amet.
            """
        ).strip())

        chunker = MarkdownChunker(file, 105)

        assert len(chunker.chunks) == 2
        assert chunker.chunks[0].file == str(file)
        assert chunker.chunks[0].start == 0
        assert chunker.chunks[0].end == 9
        assert chunker.chunks[0].size == 9
        assert chunker.chunks[1].file == str(file)
        assert chunker.chunks[1].start == 9
        assert chunker.chunks[1].end == 112
        assert chunker.chunks[1].size == 103
