from pathlib import Path
from chunkers import MarkdownChunker
from textwrap import dedent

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
        text = file.read_text()

        chunker = MarkdownChunker(file, 60)

        assert len(chunker.chunks) == 1
        assert [text[c.start:c.end] for c in chunker.chunks] == [
            "# Title\nThis is a simple section from a markdown file."
        ]
        assert chunker.chunks[0].file == str(file)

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
        text = file.read_text()

        chunker = MarkdownChunker(file, 70)

        assert len(chunker.chunks) == 2
        assert [text[c.start:c.end] for c in chunker.chunks] == [
            "# Title\nThis is a simple section from a markdown file.\n\n",
            "# Title\nThis is another simple section from a markdown file."
        ]
        assert all([c.file == str(file) for c in chunker.chunks])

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
        text = file.read_text()

        chunker = MarkdownChunker(file, 120)

        assert len(chunker.chunks) == 1
        assert all([c.file == str(file) for c in chunker.chunks])
        assert [text[c.start:c.end] for c in chunker.chunks] == [
            "# Title\nThis is a simple section from a markdown file.\n\n# Title\nThis is another simple section from a markdown file."
        ]

    def test_should_break_subsections_in_chunks_when_it_overflows_max_chunk_size(
            self,
            tmp_path: Path
        ):
            file = tmp_path / "file.md"
            file.write_text(dedent(
                """
                # Title
                Any text into my first subsection.

                ## Subsection
                This is a text that goes before the subsection.
                It just have to be large enough so my test works as expected.

                # Title 2
                Another separated section
                """
            ).strip())
            text = file.read_text()

            chunker = MarkdownChunker(file, 120)

            assert all([str(file) == c.file for c in chunker.chunks])
            assert [text[c.start:c.end] for c in chunker.chunks] == [
                "# Title\nAny text into my first subsection.\n\n",
                "## Subsection\nThis is a text that goes before the subsection.\n",
                "It just have to be large enough so my test works as expected.\n\n",
                "# Title 2\nAnother separated section"
            ]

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
        text = file.read_text()

        chunker = MarkdownChunker(file, 7)

        assert len(chunker.chunks) == 4
        assert all([c.file == str(file) for c in chunker.chunks])
        assert [text[c.start:c.end] for c in chunker.chunks] == [
            "Hello ",
            "world.\n",
            "Hello ",
            "world."
            ""
        ]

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
        text = file.read_text()

        chunker = MarkdownChunker(file, 200)

        assert len(chunker.chunks) == 3
        assert all([c.file == str(file)] for c in chunker.chunks)
        assert [text[c.start:c.end] for c in chunker.chunks] == [
            "# Lobe Chat\n\n[Lobe Chat](https://github.com/lobehub/lobe-chat) is an open-source, modern-design ChatGPT/LLMs UI/Framework.\n\n",
            "Supports speech-synthesis, multi-modal, and extensible (function call) plugin system.\n\nOne-click FREE deployment of your private OpenAI ChatGPT/Claude/Gemini/Groq/Ollama chat application.\n\n",
            "It supports vLLM as a AI model provider to efficiently serve large language models.\n\nFor details, see the tutorial [Using vLLM in LobeChat](https://lobehub.com/docs/usage/providers/vllm)."
        ]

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
        text = file.read_text()

        chunker = MarkdownChunker(file, 105)

        assert len(chunker.chunks) == 2
        assert all([c.file == str(file) for c in chunker.chunks])
        assert [text[c.start:c.end] for c in chunker.chunks] == [
            "# Title\n\n",
            "## Subsection\n\nA simple text for our subsection just to have stuff to test.\nLorem ipsum dolor sit amet."
        ]
