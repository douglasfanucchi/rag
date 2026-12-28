from .chunk import Chunk
from pathlib import Path
from typing import NewType
from re import finditer
from ast import parse, stmt, FunctionDef, AsyncFunctionDef, ClassDef


Bound = NewType("Bound", tuple[int, int])


class PythonChunker:
    def __init__(
        self,
        file: Path,
        max_chunk_size: int
    ):
        self._max_chunk_size = max_chunk_size
        self._string = file.read_text()
        self._root = parse(self._string).body
        self.file = file
        self._start_line_offsets: list[int] = [0] + [
            m.end()
            for m in finditer("\n", self._string)
        ]
        self._chunks: list[Chunk] = self._get_chunks(
            self._root,
            0,
            len(self._string)
        )

    @property
    def chunks(self) -> list[Chunk]:
        return self._chunks

    def _get_stmt_start(self, node: stmt) -> int:
        decorators: list[stmt] = getattr(node, "decorator_list", [])
        return min([node.lineno] + [
            d.lineno
            for d in decorators
        ])

    def _get_bounds(
        self,
        nodes: list[stmt],
        start: int,
        end: int
    ) -> list[Bound]:
        stmt_start_offsets: list[int] = [
            self._start_line_offsets[
                self._get_stmt_start(node) - 1
            ]
            for node in nodes
        ]
        stmt_start_offsets[0] = start
        stmt_start_offsets.append(end)
        bounds: list[Bound] = []
        for i in range(len(nodes)):
            bounds.append(
                Bound((
                    stmt_start_offsets[i],
                    stmt_start_offsets[i + 1],
                ))
            )
        return bounds

    def _get_chunks(
        self,
        nodes: list[stmt],
        start: int,
        end: int
    ) -> list[Chunk]:
        chunks: list[Chunk] = []
        bounds: list[Bound] = self._get_bounds(
            nodes,
            start,
            end
        )
        i = 0
        current_start: int | None = None
        while i < len(bounds):
            if bounds[i][1] - bounds[i][0] > self._max_chunk_size:
                if current_start is not None:
                    chunks.append(Chunk(
                        current_start,
                        bounds[i][0],
                        str(self.file)
                    ))
                if isinstance(
                    nodes[i],
                    (FunctionDef, ClassDef, AsyncFunctionDef)
                ):
                    chunks += self._get_chunks(
                        getattr(nodes[i], "body", []),
                        bounds[i][0],
                        bounds[i][1]
                    )
                else:
                    chunks += self._split_lines(bounds[i])
                current_start = None
                i += 1
                continue
            if current_start is None:
                current_start = bounds[i][0]
            if bounds[i][1] - current_start <= self._max_chunk_size:
                i += 1
                continue
            chunks.append(Chunk(
                current_start,
                bounds[i][0],
                str(self.file)
            ))
            current_start = bounds[i][0]
        if current_start is not None:
            chunks.append(Chunk(
                current_start,
                end,
                str(self.file)
            ))
        return chunks

    def _split_lines(self, bound: Bound) -> list[Chunk]:
        lines: list[int] = [bound[0]] + [
            line
            for line in self._start_line_offsets if bound[0] < line < bound[1]
        ] + [bound[1]]
        chunks: list[Chunk] = []
        chunk_start: int | None = None

        for start, end in zip(lines[0:-1], lines[1:]):
            if end - start > self._max_chunk_size:
                if chunk_start is not None:
                    chunks.append(Chunk(
                        chunk_start,
                        start,
                        str(self.file)
                    ))
                total_chunks = (end - start) // self._max_chunk_size
                for i in range(total_chunks):
                    chunks.append(Chunk(
                        start + i * self._max_chunk_size,
                        start + (i + 1) * self._max_chunk_size,
                        str(self.file)
                    ))
                if (end - start) % self._max_chunk_size:
                    chunks.append(Chunk(
                        chunks[-1].end,
                        chunks[-1].end + (end - start) % self._max_chunk_size,
                        str(self.file)
                    ))
                chunk_start = None
                continue
            if chunk_start is None:
                chunk_start = start
            if end - chunk_start <= self._max_chunk_size:
                continue
            chunks.append(Chunk(
                chunk_start,
                start,
                str(self.file)
            ))
            chunk_start = start
        if chunk_start is not None:
            chunks.append(Chunk(
                chunk_start,
                end,
                str(self.file)
            ))
        return chunks
