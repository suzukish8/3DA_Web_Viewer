from __future__ import annotations
import json
import re
from typing import Optional
SAVED_VIEWS_ATTRIBUTE_NAME = '_qifviewer.SavedViews'
_ATTRIBUTES_BLOCK_RE = re.compile('<Attributes\\s+n="(\\d+)"\\s*>(.*?)</Attributes>', re.DOTALL)
_OUR_ATTRIBUTE_RE = re.compile('[ \\t]*<AttributeStr\\s+name="' + re.escape(SAVED_VIEWS_ATTRIBUTE_NAME) + '"\\s+value="(.*?)"\\s*/>\\n?', re.DOTALL)
_QPID_CLOSE_RE = re.compile('</QPId>')
_ROOT_OPEN_TAG_RE = re.compile('<QIFDocument\\b[^>]*>')

def _escape_xml_attr(value: str) -> str:
    return value.replace('&', '&amp;').replace('"', '&quot;').replace('<', '&lt;').replace('>', '&gt;')

def _unescape_xml_attr(value: str) -> str:
    return value.replace('&quot;', '"').replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')

def _find_root_attributes_match(xml_text: str) -> Optional[re.Match]:
    boundary = xml_text.find('<Header')
    region_end = boundary if boundary != -1 else min(len(xml_text), 4000)
    return _ATTRIBUTES_BLOCK_RE.search(xml_text, 0, region_end)

def read_saved_views(xml_text: str) -> dict:
    match = _find_root_attributes_match(xml_text)
    if match is None:
        return {}
    our_match = _OUR_ATTRIBUTE_RE.search(match.group(2))
    if our_match is None:
        return {}
    try:
        return json.loads(_unescape_xml_attr(our_match.group(1)))
    except (ValueError, TypeError):
        return {}

def write_saved_views(xml_text: str, views: dict) -> str:
    encoded = _escape_xml_attr(json.dumps(views, separators=(',', ':')))
    new_attr_line = f'\t\t<AttributeStr name="{SAVED_VIEWS_ATTRIBUTE_NAME}" value="{encoded}" />\n'
    match = _find_root_attributes_match(xml_text)
    if match is None:
        if not views:
            return xml_text
        block = f'<Attributes n="1">\n{new_attr_line}\t</Attributes>\n\t'
        anchor = _QPID_CLOSE_RE.search(xml_text)
        if anchor is not None:
            insert_at = anchor.end()
            return xml_text[:insert_at] + '\n\t' + block.rstrip() + xml_text[insert_at:]
        anchor = _ROOT_OPEN_TAG_RE.search(xml_text)
        if anchor is not None:
            insert_at = anchor.end()
            return xml_text[:insert_at] + '\n\t' + block.rstrip() + xml_text[insert_at:]
        return xml_text
    count = int(match.group(1))
    body = match.group(2)
    existing = _OUR_ATTRIBUTE_RE.search(body)
    if existing is not None:
        if views:
            new_body = _OUR_ATTRIBUTE_RE.sub(new_attr_line, body)
            new_count = count
        else:
            new_body = _OUR_ATTRIBUTE_RE.sub('', body)
            new_count = count - 1
    elif views:
        new_body = body.rstrip() + '\n' + new_attr_line.rstrip('\n') + '\n\t'
        new_count = count + 1
    else:
        return xml_text
    if new_count <= 0 and (not new_body.strip()):
        return xml_text[:match.start()] + xml_text[match.end():]
    new_block = f'<Attributes n="{new_count}">{new_body}</Attributes>'
    return xml_text[:match.start()] + new_block + xml_text[match.end():]
