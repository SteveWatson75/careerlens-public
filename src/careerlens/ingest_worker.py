"""Short-lived parser worker. Receives only uploaded bytes on stdin."""
from io import BytesIO
import json
import logging
from pathlib import PurePosixPath
import re
import sys
import zipfile

from lxml import etree

from careerlens.ingestion import DocumentError, MAX_UPLOAD_BYTES, MAX_TEXT_CHARS, clean_text

MAX_EXPANDED_BYTES = 8 * 1024 * 1024
MAX_PAGES = 40
# python-docx reads direct paragraph runs only, so runs nested in these wrappers
# are silently dropped. Unwrap them so tracked insertions, content controls,
# smart tags and simple fields keep their text.
_DELETED_WRAPPERS = {'del', 'moveFrom'}
_TRANSPARENT_WRAPPERS = {
    'ins', 'moveTo', 'smartTag', 'sdt', 'sdtContent', 'fldSimple', 'customXml', 'dir', 'bdo',
}
_COLUMN_GAP = re.compile(r' {8,}')
_BULLET_LIKE = re.compile(r'^(?:[•●▪*–—-]|\d+[.)])\s+')


def _docx_lines(container):
    from docx.table import Table
    from careerlens.evidence_review import BULLET

    for block in container.iter_inner_content():
        if isinstance(block, Table):
            seen = set()
            for row in block.rows:
                for cell in row.cells:
                    # Merged cells can appear more than once in the row grid.
                    if cell._tc not in seen:
                        seen.add(cell._tc)
                        yield from _docx_lines(cell)
            continue

        text = block.text
        props = block._p.pPr
        numbering = props.numPr if props is not None else None
        style = block.style
        seen_styles = set()
        while numbering is None and style is not None and style.style_id not in seen_styles:
            seen_styles.add(style.style_id)
            props = style.element.pPr
            numbering = props.numPr if props is not None else None
            style = style.base_style
        is_list_item = numbering is not None and (numbering.numId is None or numbering.numId.val != 0)
        if is_list_item and text.strip() and not BULLET.match(text):
            # Word stores list formatting outside the paragraph text.
            yield '• ' + text.replace('\n', '\n  ')
        else:
            yield text


def _inside_deleted(element) -> bool:
    parent = element.getparent()
    while parent is not None:
        if etree.QName(parent).localname in _DELETED_WRAPPERS:
            return True
        parent = parent.getparent()
    return False


def _visible_document_xml(content: bytes) -> bytes:
    """Drop tracked deletions and unwrap containers that hide readable runs."""
    try:
        root = etree.fromstring(content)
    except etree.XMLSyntaxError:
        raise DocumentError('The DOCX document body is not valid XML.') from None
    for element in list(root.iter()):
        if not isinstance(element.tag, str):
            continue
        local = etree.QName(element).localname
        if local not in _DELETED_WRAPPERS and local not in _TRANSPARENT_WRAPPERS:
            continue
        if _inside_deleted(element):
            continue
        parent = element.getparent()
        if parent is None:
            continue
        if local in _DELETED_WRAPPERS:
            parent.remove(element)
            continue
        index = parent.index(element)
        for child in list(element):
            parent.insert(index, child)
            index += 1
        parent.remove(element)
    return etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)


def read_docx(data):
    from docx import Document
    with zipfile.ZipFile(BytesIO(data)) as archive:
        files = archive.infolist()
        if len(files) > 256 or sum(f.file_size for f in files) > MAX_EXPANDED_BYTES:
            raise DocumentError('The DOCX expands to too much data. Please use a simpler CV.')
        for entry in files:
            path = PurePosixPath(entry.filename)
            if entry.flag_bits & 1 or path.is_absolute() or '..' in path.parts or '\\' in entry.filename:
                raise DocumentError('This DOCX contains unsupported or unsafe archive entries.')
        if 'word/document.xml' not in archive.namelist():
            raise DocumentError('This is not a supported DOCX document.')
        for entry in files:
            if entry.filename.endswith(('.xml', '.rels')):
                content = archive.read(entry)
                if b'<!DOCTYPE' in content.upper() or b'<!ENTITY' in content.upper():
                    raise DocumentError('This DOCX contains unsupported XML declarations.')
        body = archive.read('word/document.xml')
        rewritten = BytesIO()
        with zipfile.ZipFile(rewritten, 'w', zipfile.ZIP_DEFLATED) as target:
            for entry in files:
                content = body if entry.filename == 'word/document.xml' else archive.read(entry)
                if entry.filename == 'word/document.xml':
                    content = _visible_document_xml(content)
                target.writestr(entry.filename, content)
    document = Document(BytesIO(rewritten.getvalue()))
    lines = list(_docx_lines(document))
    if not any(line.strip() for line in lines) and b'<w:txbxContent' in body:
        raise DocumentError('This DOCX stores its text in text boxes, which are not supported. Paste its text instead.')
    return clean_text('\n'.join(lines))


def _column_segments(line):
    """Split a layout-mode line into text segments separated by a wide gap."""
    segments = []
    start = 0
    for match in _COLUMN_GAP.finditer(line):
        segments.append((start, line[start:match.start()].rstrip()))
        start = match.end()
    segments.append((start, line[start:].rstrip()))
    return [(offset, value) for offset, value in segments if value.strip()]


def _reorder_columns(layout):
    """Return true side-by-side columns in reading order, or None if unsure.

    pypdf keeps content-stream order, so a genuine two-column CV interleaves the
    columns on the same line. Only reorder when a stable pair of columns carries
    bullet content; tabular contact blocks and right-aligned dates stay in their
    original row order.
    """
    lines = layout.splitlines()
    multi = [segments for segments in map(_column_segments, lines) if len(segments) >= 2]
    if len(multi) < 3:
        return None
    two = [segments for segments in multi
           if len(segments) == 2 and segments[0][0] < 8 and 20 <= segments[1][0] <= 220]
    if len(two) < 3 or len(two) < 0.6 * len(multi):
        return None
    starts = [segments[1][0] for segments in two]
    if max(starts) - min(starts) > 12:
        return None
    if not any(_BULLET_LIKE.match(value) for segments in two for _, value in segments):
        return None
    # A single-column CV often puts a right-aligned date beside each bullet. Those
    # rows look like two columns but moving the dates away from their role would
    # lose employment context, so require at least one real right-hand text cell.
    from careerlens.evidence_review import DATE_OR_PAGE_LINE
    right_values = [value for segments in two for _, value in segments[1:]]
    if all(DATE_OR_PAGE_LINE.match(value) for value in right_values):
        return None
    threshold = (min(starts) + max(segments[0][0] for segments in two)) // 2
    left, right = [], []
    for line in lines:
        for offset, value in _column_segments(line):
            (left if offset < threshold else right).append(value.strip())
    if len(left) < 3 or len(right) < 3:
        return None
    return '\n'.join(left + right)


def _page_text(page):
    plain = page.extract_text() or ''
    try:
        layout = page.extract_text(extraction_mode='layout') or ''
    except Exception:
        return plain
    if len(layout) > MAX_TEXT_CHARS * 2:
        return plain
    return _reorder_columns(layout) or plain


def read_pdf(data):
    from pypdf import PdfReader, apply_configuration
    with apply_configuration(
        maximum_declared_stream_length=MAX_EXPANDED_BYTES,
        zlib_maximum_output_length=MAX_EXPANDED_BYTES,
        lzw_maximum_output_length=MAX_EXPANDED_BYTES,
        run_length_maximum_output_length=MAX_EXPANDED_BYTES,
        brotli_maximum_output_length=MAX_EXPANDED_BYTES,
        array_based_stream_maximum_output_length=MAX_EXPANDED_BYTES,
        stream_decoding_work_maximum_length=MAX_EXPANDED_BYTES * 2,
        stream_parsing_work_maximum_count=100_000,
        page_tree_maximum_entries=200,
        page_tree_maximum_depth=20,
        xform_maximum_invocations_per_extraction=100,
        jbig2dec_binary=None,
    ):
        reader = PdfReader(BytesIO(data), strict=True, root_object_recovery_limit=200,
                           xref_stream_maximum_entries=20_000, xref_rebuild_maximum_entries=20_000)
        if reader.is_encrypted:
            raise DocumentError('Password-protected PDFs are not supported. Use an unlocked copy or paste the text.')
        if len(reader.pages) > MAX_PAGES:
            raise DocumentError('Please use a PDF with no more than 40 pages.')
        pages = []
        for page in reader.pages:
            pages.append(_page_text(page))
            if sum(map(len, pages)) > MAX_TEXT_CHARS:
                raise DocumentError('This PDF contains too much text. Please use a shorter CV.')
        return clean_text('\n\n'.join(pages))


def main():
    logging.disable(logging.CRITICAL)
    try:
        data = sys.stdin.buffer.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise DocumentError('The file is too large. The upload limit is 5 MB.')
        text = read_pdf(data) if sys.argv[1] == '.pdf' else read_docx(data)
        print(json.dumps({'text': text}))
        return 0
    except DocumentError as error:
        print(json.dumps({'error': str(error)}))
    except Exception:
        print(json.dumps({'error': 'This document could not be read safely. Try another file or paste its text.'}))
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
