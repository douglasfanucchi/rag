from dataclasses import dataclass
from pathlib import Path
from .python_chunker import Chunk, Bound
from re import finditer
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode


@dataclass
class MarkdownSection:
    position_on_tree: int
    bound: Bound


@dataclass
class MarkdownChunker:
    file: Path
    max_chunk_size: int

    def __post_init__(self) -> None:
        self._text = self.file.read_text()
        tokens = MarkdownIt("commonmark").parse(
            self._text
        )
        self._tree = SyntaxTreeNode(tokens)
        lines_match = finditer("\n", self._text)
        self._lines_offset = [0] + [
            m.end()
            for m in lines_match
        ]
        self._chunks = self._get_chunks(
            self._tree.children,
            1,
            0,
            len(self._text)
        )

    def _get_chunks(
        self,
        nodes: list[SyntaxTreeNode],
        level: int,
        start_offset: int,
        end_offset: int
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        sections: list[MarkdownSection] = self._get_sections(
            nodes,
            level,
            end_offset
        )

        if not sections or sections[0].bound[0] > start_offset:
            chunks += self._chunk_text_with_no_sections(
                sections,
                start_offset,
                end_offset
            )

        if not sections:
            return chunks

        chunk_start: MarkdownSection = sections[0]
        chunk_end: MarkdownSection = sections[0]

        for section in sections[1:]:
            if chunk_end.bound[1] - chunk_start.bound[0] > self.max_chunk_size:
                start_index = chunk_start.position_on_tree
                end_index = section.position_on_tree
                chunks.extend(
                    self._get_chunks(
                        nodes[start_index:end_index],
                        level + 1,
                        chunk_start.bound[0],
                        chunk_end.bound[1]
                    )
                )
                chunk_start = section
                chunk_end = section
                continue
            if section.bound[1] - chunk_start.bound[0] > self.max_chunk_size:
                chunks.append(Chunk(
                    chunk_start.bound[0],
                    chunk_end.bound[1],
                    str(self.file)
                ))
                chunk_start = section
                chunk_end = section
                continue
            chunk_end = section
        if chunk_end.bound[1] - chunk_start.bound[0] > self.max_chunk_size:
            start_index = chunk_start.position_on_tree
            end_index = len(nodes) - 1
            chunks.extend(
                self._get_chunks(
                    nodes[start_index:end_index],
                    level + 1,
                    chunk_start.bound[0],
                    chunk_end.bound[1]
                )
            )
        else:
            chunks.append(Chunk(
                chunk_start.bound[0],
                chunk_end.bound[1],
                str(self.file)
            ))
        return chunks

    def _get_sections(
        self,
        section_nodes: list[SyntaxTreeNode],
        level: int,
        end_offset: int
    ) -> list[MarkdownSection]:
        section_bounds: list[dict[str, int]] = [
            {
                "node_index": i,
                "offset": self._lines_offset[node.map[0]]
            }
            for i, node in enumerate(section_nodes)
            if node.type == "heading" and int(node.tag[1:]) == level
        ] + [{"node_index": -1, "offset": end_offset}]

        return [
           MarkdownSection(
               curr["node_index"],
               Bound((curr["offset"], next["offset"]))
            )
           for curr, next in zip(section_bounds[:-1], section_bounds[1:])
        ]

    def _chunk_text_with_no_sections(
        self,
        sections: list[MarkdownSection],
        start_offset: int,
        end_offset: int
    ) -> list[Chunk]:
        chunks: list[Chunk] = []

        subtext_end = end_offset
        if sections:
            subtext_end = sections[0].bound[0]
        subtext = self._text[start_offset:subtext_end]
        lines = subtext.splitlines(keepends=True)
        simple_chunk_start: int = start_offset
        simple_chunk_end: int = start_offset + len(lines[0])
        for line in lines[1:]:
            line_len = len(line)
            chunk_size = simple_chunk_end - simple_chunk_start
            if chunk_size > self.max_chunk_size:
                chunk_str = subtext[simple_chunk_start:simple_chunk_end]
                chunks += self._chunk_line(chunk_str, simple_chunk_start)
                simple_chunk_start = simple_chunk_end
                simple_chunk_end = simple_chunk_start + line_len
                continue
            if chunk_size + line_len > self.max_chunk_size:
                chunks.append(Chunk(
                    simple_chunk_start,
                    simple_chunk_end,
                    str(self.file)
                ))
                simple_chunk_start = simple_chunk_end
                simple_chunk_end = simple_chunk_start + line_len
                continue
            simple_chunk_end += line_len
        chunk_size = simple_chunk_end - simple_chunk_start
        if chunk_size > self.max_chunk_size:
            chunk_str = subtext[simple_chunk_start:simple_chunk_end]
            chunks.extend(self._chunk_line(chunk_str, simple_chunk_start))
        else:
            chunks.append(Chunk(
                simple_chunk_start,
                simple_chunk_end,
                str(self.file)
            ))
        return chunks

    def _chunk_line(self, line: str, start: int) -> list[Chunk]:
        chunks: list[Chunk] = []
        tmp_words = line.split(" ")
        words = [
            word + " " if i < len(tmp_words) - 1 else word
            for i, word in enumerate(tmp_words)
        ]
        for word in words:
            chunks.append(Chunk(
                start,
                start + len(word),
                str(self.file)
            ))
            start += len(word)
        return chunks

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks
