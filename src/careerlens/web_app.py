"""Local-only CV evidence review server. No inference or research-data access."""
from __future__ import annotations

import argparse
from contextlib import asynccontextmanager
import asyncio
import json
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from careerlens.evidence_review import ReviewConflict, ReviewStore, ReviewUpdate, StrictModel
from careerlens.followup import AnswerUpdate, ApplyRequest, FollowUpConflict, FollowUpStore
from careerlens.human_review import CompetencyReview, OverallReview
from careerlens.product_framework import FrameworkRegistry
from careerlens.product_jobs import AssessmentJobs
from careerlens.ingestion import DocumentError, MAX_TEXT_CHARS, MAX_UPLOAD_BYTES, extract_document

MAX_BODY = MAX_UPLOAD_BYTES + 256 * 1024


class LocalRequestGuard:
    def __init__(self, app):
        self.app = app
        self.slots = asyncio.Semaphore(2)

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        origin = headers.get(b'origin')
        expected = scope.get('scheme', 'http').encode() + b'://' + headers.get(b'host', b'')
        if origin and origin != expected or headers.get(b'sec-fetch-site') == b'cross-site':
            return await JSONResponse({'detail': 'Only requests from this local page are allowed.'}, 403)(scope, receive, send)

        async def secure_send(message):
            if message['type'] == 'http.response.start':
                message.setdefault('headers', []).extend([
                    (b'cache-control', b'no-store'), (b'x-content-type-options', b'nosniff'),
                    (b'content-security-policy', b"default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")])
            await send(message)

        if scope['method'] not in ('POST', 'PUT', 'PATCH'):
            return await self.app(scope, receive, secure_send)
        async with self.slots:
            body = bytearray()
            try:
                async with asyncio.timeout(20):
                    while True:
                        message = await receive()
                        if message['type'] == 'http.disconnect':
                            return
                        body.extend(message.get('body', b''))
                        if len(body) > MAX_BODY:
                            return await JSONResponse({'detail': 'The request is too large. Uploads are limited to 5 MB.'}, 413)(scope, receive, secure_send)
                        if not message.get('more_body'):
                            break
            except TimeoutError:
                return await JSONResponse({'detail': 'The upload timed out. Please try again.'}, 408)(scope, receive, secure_send)
            delivered = False

            async def buffered_receive():
                nonlocal delivered
                if not delivered:
                    delivered = True
                    return {'type': 'http.request', 'body': bytes(body), 'more_body': False}
                return await receive()

            await self.app(scope, buffered_receive, secure_send)


class AssessmentRequest(StrictModel):
    version: int = Field(ge=1)
    framework_id: str = Field(min_length=1, max_length=64)
    previous_assessment_id: str | None = Field(default=None, pattern=r'^[a-f0-9]{32}$')


class PastedCV(StrictModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    filename: str = Field(default='Pasted CV.txt', min_length=1, max_length=160)


def review_revision(before, after):
    """Additive save feedback; the saved document shape is unchanged.

    The review page needs to distinguish "saved" from "saved and confirmation was
    reset". Evidence identifiers are stable, so changed/removed rows can be named
    without returning a second copy of the document or inventing new persistence.
    """
    previous = {row.evidence.id: row for row in before.evidence}
    current = {row.evidence.id: row for row in after.evidence}
    changed = sorted(
        identifier for identifier, row in current.items()
        if identifier not in previous
        or row.evidence != previous[identifier].evidence
        or row.origin != previous[identifier].origin
    )
    return {
        'previous_version': before.version,
        'confirmation_reset': before.confirmed and not after.confirmed,
        'changed_evidence_ids': changed,
        'removed_evidence_ids': sorted(set(previous) - set(current)),
    }


def create_app(storage_dir: Path | None = None, frontend_dir: Path | None = None, framework_directories: tuple[Path, ...] = (), model_dir: Path | None = None):
    root = Path(__file__).resolve().parents[2]
    store = ReviewStore(storage_dir or root / 'data/application/documents')
    registry = FrameworkRegistry(framework_directories)
    jobs = AssessmentJobs(store.directory / 'assessments', store, registry, model_dir or root / 'models/qwen3-4b-4bit')
    followups = FollowUpStore(store.directory / 'followups')

    @asynccontextmanager
    async def lifespan(app):
        yield
        jobs.shutdown()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.store = store
    app.state.jobs = jobs
    app.state.followups = followups
    app.state.frameworks = registry
    app.add_middleware(LocalRequestGuard)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['127.0.0.1', 'localhost', '[::1]'])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse({'detail': 'Some fields are invalid. Check text lengths and required evidence fields.'}, 422)

    @app.exception_handler(FileNotFoundError)
    async def not_found(request, exc):
        return JSONResponse({'detail': 'This review was not found.'}, 404)

    @app.exception_handler(ReviewConflict)
    @app.exception_handler(FollowUpConflict)
    async def conflict(request, exc):
        return JSONResponse({'detail': str(exc)}, 409)

    @app.exception_handler(DocumentError)
    async def document_error(request, exc):
        return JSONResponse({'detail': str(exc)}, 400)

    @app.exception_handler(ValueError)
    async def invalid_review(request, exc):
        return JSONResponse({'detail': str(exc)}, 400)

    @app.post('/api/documents/{identifier}/assessments', status_code=202)
    def start_assessment(identifier: str, selection: AssessmentRequest):
        try:
            return jobs.start(identifier, selection.version, selection.framework_id, selection.previous_assessment_id)
        except RuntimeError as error:
            raise HTTPException(409, str(error)) from None

    @app.get('/api/assessments/{identifier}')
    def assessment(identifier: str):
        return jobs.get(identifier)

    @app.post('/api/assessments/{identifier}/cancel')
    def cancel_assessment(identifier: str):
        return jobs.cancel(identifier)

    @app.put('/api/assessments/{identifier}/human-review/overall')
    def save_overall_review(identifier: str, review: OverallReview):
        return jobs.save_human_review(identifier, review)

    @app.put('/api/assessments/{identifier}/human-review/competencies/{competency_id}')
    def save_competency_review(identifier: str, competency_id: str, review: CompetencyReview):
        return jobs.save_human_review(identifier, review, competency_id)

    @app.get('/api/assessments/{identifier}/followups')
    def assessment_followups(identifier: str):
        return followups.get_or_create(jobs.get(identifier))

    @app.put('/api/assessments/{identifier}/followups')
    def save_assessment_followups(identifier: str, update: AnswerUpdate):
        return followups.save(identifier, update)

    @app.post('/api/assessments/{identifier}/followups/apply')
    def apply_assessment_followups(identifier: str, request: ApplyRequest):
        record, document = followups.apply(identifier, request, store)
        return {'followup': record, 'review': document}

    @app.get('/api/demo')
    def recorded_demo():
        path = Path(__file__).parent / 'demo/recorded.json'
        if not path.is_file():
            raise HTTPException(503, 'The genuine recorded demonstration is not available yet.')
        return json.loads(path.read_text())

    @app.get('/api/frameworks')
    def frameworks():
        return [f.summary() for f in registry.frameworks.values()]

    @app.get('/api/frameworks/{identifier}')
    def framework(identifier: str):
        return registry.get(identifier).summary()

    @app.get('/api/health')
    def health():
        return {'status': 'ok', 'extraction_method': 'verbatim'}

    @app.post('/api/documents/upload', status_code=201)
    def upload(file: UploadFile = File(...)):
        try:
            data = file.file.read(MAX_UPLOAD_BYTES + 1)
            text = extract_document(file.filename or '', data, file.content_type)
            return store.create(file.filename or '', text)
        finally:
            file.file.close()

    @app.post('/api/documents/text', status_code=201)
    def paste(cv: PastedCV):
        return store.create(cv.filename, cv.text)

    @app.get('/api/documents/{identifier}')
    def get_document(identifier: str):
        return store.get(identifier)

    @app.put('/api/documents/{identifier}')
    def update_document(identifier: str, update: ReviewUpdate):
        before = store.get(identifier)
        document = store.update(identifier, update)
        payload = document.model_dump(mode='json')
        payload.update(review_revision(before, document))
        return payload

    @app.delete('/api/documents/{identifier}', status_code=204)
    def delete_document(identifier: str):
        followups.delete_review(identifier)
        jobs.delete_review(identifier)

    @app.get('/api/documents/{identifier}/export')
    def export_document(identifier: str):
        document = store.get(identifier)
        if not document.confirmed:
            raise HTTPException(409, 'Confirm the evidence before exporting it.')
        return JSONResponse([row.evidence.model_dump() for row in document.evidence],
                            headers={'Content-Disposition': 'attachment; filename="reviewed-evidence.json"'})

    frontend = frontend_dir or root / 'web/dist'
    if frontend.is_dir():
        app.mount('/', StaticFiles(directory=frontend, html=True), name='review')
    else:
        @app.get('/')
        def missing_frontend():
            return JSONResponse({'detail': 'Build the review page first: npm --prefix web run build'}, 503)
    return app


def main():
    parser = argparse.ArgumentParser(description='Run the local CareerLens evidence review page.')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--data-dir', type=Path)
    parser.add_argument('--model-dir', type=Path,
                        help='Local MLX model snapshot (default: models/qwen3-4b-4bit).')
    parser.add_argument('--framework-dir', type=Path, action='append', default=[])
    args = parser.parse_args()
    import uvicorn
    uvicorn.run(create_app(args.data_dir, framework_directories=tuple(args.framework_dir),
                           model_dir=args.model_dir),
                host='127.0.0.1', port=args.port, access_log=False)


if __name__ == '__main__':
    main()
