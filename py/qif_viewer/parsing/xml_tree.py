from __future__ import annotations
import re
import xml.parsers.expat as expat
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class XmlTreeNode:
    tag: str
    attrib: dict[str, str]
    start_line: int
    end_line: int
    children: list['XmlTreeNode'] = field(default_factory=list)
    text: str = ''
    parent: Optional['XmlTreeNode'] = field(default=None, repr=False, compare=False)

def build_xml_tree(text: str) -> tuple[XmlTreeNode, dict[str, 'XmlTreeNode']]:
    root: XmlTreeNode | None = None
    stack: list[XmlTreeNode] = []
    id_index: dict[str, XmlTreeNode] = {}
    parser = expat.ParserCreate()

    def start(name: str, attrs: dict) -> None:
        node = XmlTreeNode(tag=name, attrib=dict(attrs), start_line=parser.CurrentLineNumber, end_line=parser.CurrentLineNumber, parent=stack[-1] if stack else None)
        if stack:
            stack[-1].children.append(node)
        stack.append(node)
        id_value = attrs.get('id')
        if id_value is not None:
            id_index[id_value] = node

    def end(name: str) -> None:
        nonlocal root
        node = stack.pop()
        node.end_line = parser.CurrentLineNumber
        if not stack:
            root = node

    def chardata(data: str) -> None:
        if stack:
            stack[-1].text += data
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = chardata
    parser.Parse(text, True)
    if root is None:
        raise expat.ExpatError('no root element found')
    return (root, id_index)

def find_node_at_line(root: XmlTreeNode, line: int) -> Optional[XmlTreeNode]:
    if not root.start_line <= line <= root.end_line:
        return None
    for child in root.children:
        found = find_node_at_line(child, line)
        if found is not None:
            return found
    return root
_STEP_ENTITY_START_RE = re.compile('\\s*(?:#(\\d+)\\s*=\\s*)?(\\(|[A-Za-z_][A-Za-z0-9_]*)')

def build_step_tree(text: str) -> tuple[XmlTreeNode, dict[str, 'XmlTreeNode']]:
    lines = text.splitlines()
    root = XmlTreeNode(tag='ISO-10303-21', attrib={}, start_line=1, end_line=max(len(lines), 1))
    id_index: dict[str, XmlTreeNode] = {}
    section: XmlTreeNode | None = None
    entity_start = 0
    entity_lines: list[str] = []
    in_comment = False
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        if entity_lines:
            entity_lines.append(raw)
        elif in_comment:
            if '*/' in stripped:
                in_comment = False
            continue
        else:
            if not stripped:
                continue
            if stripped.startswith('/*') and '*/' not in stripped:
                in_comment = True
                continue
            upper = stripped.upper()
            if upper in ('HEADER;', 'DATA;') or upper.startswith('DATA;'):
                section = XmlTreeNode(tag=upper.rstrip(';'), attrib={}, start_line=lineno, end_line=lineno, parent=root)
                root.children.append(section)
                continue
            if upper.startswith('ENDSEC'):
                if section is not None:
                    section.end_line = lineno
                    section = None
                continue
            if section is None or not _STEP_ENTITY_START_RE.match(stripped):
                continue
            entity_start = lineno
            entity_lines = [raw]
        if entity_lines and stripped.endswith(';'):
            statement = '\n'.join(entity_lines)
            m = _STEP_ENTITY_START_RE.match(statement)
            name = 'COMPLEX_ENTITY' if m.group(2) == '(' else m.group(2)
            attrib = {'id': f'#{m.group(1)}'} if m.group(1) else {}
            node = XmlTreeNode(tag=name, attrib=attrib, start_line=entity_start, end_line=lineno, text=statement.strip(), parent=section)
            section.children.append(node)
            if attrib:
                id_index[attrib['id']] = node
            entity_lines = []
    return (root, id_index)
