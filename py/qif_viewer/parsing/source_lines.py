from __future__ import annotations
import xml.parsers.expat as expat

def build_line_index(path: str) -> dict[str, tuple[int, int]]:
    index: dict[str, tuple[int, int]] = {}
    stack: list[tuple[str | None, int]] = []
    parser = expat.ParserCreate()

    def start(name: str, attrs: dict) -> None:
        stack.append((attrs.get('id'), parser.CurrentLineNumber))

    def end(name: str) -> None:
        id_value, start_line = stack.pop()
        if id_value is not None:
            index[id_value] = (start_line, parser.CurrentLineNumber)
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    with open(path, 'rb') as f:
        parser.ParseFile(f)
    return index
