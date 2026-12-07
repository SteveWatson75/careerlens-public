"""Bounded local document ingestion; no model, research data or network access."""
from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 100_000
PARSER_TIMEOUT_SECONDS = 12
PARSER_MEMORY_KIB = 256 * 1024
CONTENT_TYPES = {
    '.txt': 'text/plain', '.pdf': 'application/pdf',
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
}


class DocumentError(ValueError):
    pass


def clean_text(text: str) -> str:
    text = text.replace('\r\n', '\n').replace('\r', '\n').strip('\ufeff \n\t')
    if len(text) > MAX_TEXT_CHARS:
        raise DocumentError('The document has too much text. Please use a CV under 100,000 characters.')
    if any(ord(c) < 32 and c not in '\n\t' for c in text):
        raise DocumentError('The file contains binary or unsupported text. Please use UTF-8 text, PDF or DOCX.')
    if not text.strip():
        raise DocumentError('No readable text was found. If this is a scanned or image-only document, paste the CV text instead.')
    return text


def safe_filename(filename: str) -> str:
    name = filename.replace('\\', '/').rsplit('/', 1)[-1].strip()
    if not name or len(name) > 160 or re.search(r'[\x00-\x1f\x7f]', name):
        raise DocumentError('Please use a filename under 160 characters without control characters.')
    return name


def extract_document(filename: str, data: bytes, content_type: str | None = None) -> str:
    name = safe_filename(filename)
    suffix = Path(name).suffix.lower()
    if suffix not in CONTENT_TYPES:
        raise DocumentError('Supported formats are PDF, DOCX and UTF-8 TXT.')
    if content_type and content_type.split(';', 1)[0].lower() not in (CONTENT_TYPES[suffix], 'application/octet-stream'):
        raise DocumentError('The file type does not match its extension.')
    if not data:
        raise DocumentError('The file is empty. Please choose a CV containing text.')
    if len(data) > MAX_UPLOAD_BYTES:
        raise DocumentError('The file is too large. The upload limit is 5 MB.')
    if suffix == '.txt':
        try:
            return clean_text(data.decode('utf-8-sig'))
        except UnicodeDecodeError:
            raise DocumentError('Text files must use UTF-8 encoding. You can also paste your CV text.') from None
    if suffix == '.pdf' and not data.startswith(b'%PDF-'):
        raise DocumentError('This is not a valid PDF file.')
    if suffix == '.docx' and not data.startswith(b'PK\x03\x04'):
        raise DocumentError('This is not a valid DOCX file.')
    return clean_text(_run_parser(suffix, data))


def _run_parser(suffix: str, data: bytes) -> str:
    # Separate process prevents a malformed document from taking down the API.
    # Spools are private, unnamed and removed immediately after parsing.
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as result:
        source.write(data)
        source.seek(0)
        child = subprocess.Popen([sys.executable, '-m', 'careerlens.ingest_worker', suffix],
                                 stdin=source, stdout=result, stderr=subprocess.DEVNULL)
        deadline = time.monotonic() + PARSER_TIMEOUT_SECONDS
        try:
            while child.poll() is None:
                if time.monotonic() >= deadline:
                    raise DocumentError('Reading this document took too long. Try a simpler file or paste the text.')
                if result.seek(0, 2) > MAX_TEXT_CHARS * 8:
                    raise DocumentError('The document produced too much text. Please use a smaller CV.')
                memory = subprocess.run(['ps', '-p', str(child.pid), '-o', 'rss='], capture_output=True, text=True, timeout=1)
                if memory.returncode and child.poll() is None:
                    raise DocumentError('The parser could not be monitored safely. Please paste your CV text instead.')
                if memory.stdout.strip() and int(memory.stdout.strip()) > PARSER_MEMORY_KIB:
                    raise DocumentError('The document needs too much memory. Try a simpler file or paste the text.')
                time.sleep(.05)
            result.seek(0)
            try:
                response = json.loads(result.read(MAX_TEXT_CHARS * 8))
            except (ValueError, UnicodeDecodeError):
                raise DocumentError('The document could not be read. Try another file or paste the text.') from None
            if child.returncode or 'text' not in response:
                raise DocumentError(response.get('error', 'The document could not be read. Please paste its text.'))
            return response['text']
        except (OSError, subprocess.TimeoutExpired):
            raise DocumentError('The document could not be read safely. Please paste your CV text instead.') from None
        finally:
            if child.poll() is None:
                child.kill()
            try:
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                # Never let reaping replace the explicit parse error already raised.
                pass
