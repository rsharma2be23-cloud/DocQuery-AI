"""FastAPI service for authenticated, isolated document workspaces."""

import asyncio
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from hmac import compare_digest
import json
import logging
import os
from pathlib import Path
import re
from threading import BoundedSemaphore, Event, Lock
from time import monotonic, perf_counter
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.exceptions import HTTPException

from .answers import Provider, query_workspace
from .observability import Recorder, resources
from .services import cancellation, config, telemetry
from .workspaces import ServiceError, Workspaces

LOG = logging.getLogger("docquery.api")
DocumentId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
JobId = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{32}$")]
MAX_PDF = 16 * 1024 * 1024
MAX_JSON = 16 * 1024
MAX_PAGES = 100


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=1000)
    documents: list[DocumentId] = Field(default_factory=list, max_length=5)
    limit: int = Field(default=5, ge=1, le=10)
    external: bool = False
    consent: bool = False


class DocumentRecord(BaseModel):
    id: DocumentId
    name: str
    bytes: int | None = None


class JobRecord(BaseModel):
    id: JobId
    state: str
    action: str
    stage: str
    created: float
    updated: float
    error: str | None


class AnswerRecord(BaseModel):
    generation: JobId
    status: str
    source: str
    answer: str | None = None
    passages: list[dict] | None = None
    claims: list[dict] | None = None
    calculation: dict | None = None
    fields: dict | None = None
    tokens: int | None = None


def identities(raw):
    tokens = json.loads(raw)
    if not isinstance(tokens, dict) or not 1 <= len(tokens) <= 100:
        raise ValueError("Configure 1–100 workspace credentials")
    if not all(
        isinstance(key, str)
        and re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key)
        and isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9_-]{32,128}", value)
        for key, value in tokens.items()
    ) or len(set(tokens.values())) != len(tokens):
        raise ValueError("Use unique high-entropy bearer credentials")
    return tokens


def consume(data, name):
    import fitz
    from .services.parser import pdf_lock

    if not re.fullmatch(r"[ \w.-]{1,120}\.[pP][dD][fF]", name) or name.startswith(
        (".", " ")
    ):
        raise ServiceError(422, "invalid_filename")
    if not data.startswith(b"%PDF-"):
        raise ServiceError(415, "invalid_pdf")
    try:
        with pdf_lock, fitz.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass or not 1 <= len(pdf) <= MAX_PAGES:
                raise ServiceError(422, "pdf_limits")
            if any(
                not (1 <= page.rect.width <= 2880 and 1 <= page.rect.height <= 2880)
                for page in pdf
            ):
                raise ServiceError(422, "pdf_limits")
    except (RuntimeError, ValueError) as exc:
        if isinstance(exc, ServiceError):
            raise
        raise ServiceError(422, "invalid_pdf") from exc


class Executor:
    def __init__(self, workers, queue_capacity=4):
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="api-request")
        self.slots = BoundedSemaphore(workers + queue_capacity)
        self.capacity = workers + queue_capacity
        self.inflight = 0
        self.lock = Lock()
        self.queue = Counter()

    async def call(self, fn, *args, timeout=15):
        if not self.slots.acquire(blocking=False):
            telemetry.observe("request_rejected", items=1)
            raise ServiceError(429, "request_queue_full")
        with self.lock:
            self.inflight += 1
        queued = perf_counter()
        abandoned = Event()

        def run():
            if abandoned.is_set():
                return
            elapsed = perf_counter() - queued
            with self.lock:
                self.queue.update(count=1, seconds=elapsed)
            telemetry.observe("request_queue", elapsed)
            if elapsed >= timeout:
                raise ServiceError(504, "request_deadline")
            token = cancellation.request.set(abandoned)
            try:
                return fn(*args)
            finally:
                cancellation.request.reset(token)

        def release(_=None):
            with self.lock:
                self.inflight -= 1
            self.slots.release()

        try:
            future = self.pool.submit(copy_context().run, run)
        except BaseException:
            release()
            raise
        future.add_done_callback(release)
        wrapped = asyncio.wrap_future(future)

        def abandon():
            abandoned.set()
            # Retrieve any exception after the response has already ended.
            wrapped.add_done_callback(
                lambda result: None if result.cancelled() else result.exception()
            )

        try:
            return await asyncio.wait_for(
                # Keep the admission slot until the worker removes this item
                # from the executor queue, including after a client timeout.
                asyncio.shield(wrapped),
                timeout=max(0, timeout - (perf_counter() - queued)),
            )
        except TimeoutError as exc:
            abandon()
            telemetry.observe("request_timeout", items=1)
            raise ServiceError(504, "request_deadline") from exc
        except asyncio.CancelledError:
            abandon()
            telemetry.observe("request_cancelled", items=1)
            raise


class BodyLimit:
    """Reject oversized bodies before validation, including chunked uploads."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = MAX_PDF if scope["path"] == "/v1/documents" else MAX_JSON
        declared = [v for k, v in scope["headers"] if k == b"content-length"]
        if declared:
            if len(declared) != 1 or not declared[0].isdigit():
                raise ServiceError(400, "invalid_content_length")
            size = declared[0].lstrip(b"0") or b"0"
            if len(size) > len(str(limit)) or int(size) > limit:
                raise ServiceError(413, "body_too_large")
        total = 0

        async def bounded_receive():
            nonlocal total
            event = await receive()
            total += len(event.get("body", b""))
            if total > limit:
                raise ServiceError(413, "body_too_large")
            return event

        await self.app(scope, bounded_receive, send)


def create_app(
    root=None,
    tokens=None,
    *,
    requests=4,
    deadline=15,
    enable_provider=None,
    readiness=None,
    observability=None,
):
    @asynccontextmanager
    async def lifespan(app):
        app.state.tokens = identities(
            json.dumps(tokens)
            if tokens is not None
            else os.getenv("DOCQUERY_TOKENS", "{}")
        )
        request_workers = int(os.getenv("DOCQUERY_REQUEST_WORKERS", str(requests)))
        request_timeout = float(os.getenv("DOCQUERY_REQUEST_SECONDS", str(deadline)))
        queue_capacity = int(os.getenv("DOCQUERY_REQUEST_QUEUE", "4"))
        if not (
            1 <= request_workers <= 8
            and 0.01 <= request_timeout <= 90
            and 0 <= queue_capacity <= 12
        ):
            raise ValueError("Invalid request worker, queue or deadline configuration")
        app.state.executor = Executor(request_workers, queue_capacity)
        app.state.deadline = request_timeout
        index_workers = int(os.getenv("DOCQUERY_INDEX_WORKERS", "1"))
        index_timeout = int(os.getenv("DOCQUERY_INDEX_SECONDS", "180"))
        if not 1 <= index_workers <= 2 or not 1 <= index_timeout <= 900:
            raise ValueError("Invalid indexing worker or deadline configuration")
        app.state.store = Workspaces(
            root or os.getenv("DOCQUERY_DATA", str(Path(config.DATA_DIR) / "api")),
            index_workers,
            index_timeout,
        )
        app.state.provider = Provider(
            enable_provider
            if enable_provider is not None
            else os.getenv("DOCQUERY_GROQ") == "on"
        )
        app.state.telemetry = Recorder(
            os.getenv("DOCQUERY_TELEMETRY", "on") == "on"
            if observability is None
            else observability
        )
        app.state.rates = defaultdict(deque)
        app.state.lock = Lock()
        app.state.readiness_lock = Lock()
        try:
            yield
        finally:
            app.state.executor.pool.shutdown(wait=True, cancel_futures=True)
            app.state.store.close()

    app = FastAPI(title="DocQuery-AI", lifespan=lifespan)
    app.add_middleware(BodyLimit)
    origins = [
        value.strip()
        for value in os.getenv("DOCQUERY_CORS", "").split(",")
        if value.strip()
    ]
    if "*" in origins:
        raise ValueError("Explicit CORS origins required")
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Authorization", "Content-Type", "X-Filename"],
        )

    def error(request, status, code):
        return JSONResponse(
            status_code=status,
            content={"error": {"code": code, "request_id": request.state.request_id}},
            headers={"WWW-Authenticate": "Bearer"} if status == 401 else None,
        )

    @app.middleware("http")
    async def request_lifecycle(request, call_next):
        request.state.request_id = uuid4().hex
        request.state.operation = "other"
        start = monotonic()
        token = config.private_request.set(True)
        recorder = app.state.telemetry
        trace = telemetry.sink.set(recorder.bind(request.state.request_id))
        try:
            response = await call_next(request)
        except ServiceError as exc:
            response = error(request, exc.status, exc.code)
        except Exception as exc:
            LOG.error(
                "internal_error request_id=%s type=%s",
                request.state.request_id,
                type(exc).__name__,
            )
            response = error(request, 500, "internal_error")
        finally:
            telemetry.sink.reset(trace)
            config.private_request.reset(token)
        response.headers["X-Request-ID"] = request.state.request_id
        response.headers["Cache-Control"] = "no-store"
        elapsed = monotonic() - start
        recorder.response(request.state.operation, response.status_code, elapsed)
        if recorder.enabled and LOG.isEnabledFor(logging.INFO):
            LOG.info(
                "%s",
                json.dumps(
                    dict(
                        request_id=request.state.request_id,
                        operation=request.state.operation,
                        status=response.status_code,
                        headers_ms=round(elapsed * 1000, 3),
                    )
                ),
            )
        return response

    @app.exception_handler(ServiceError)
    async def service_error(request, exc):
        return error(request, exc.status, exc.code)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return error(request, 422, "invalid_request")

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        return error(request, exc.status_code, "http_error")

    async def identity(authorization: Annotated[str | None, Header()] = None):
        if not authorization or not authorization.startswith("Bearer "):
            raise ServiceError(401, "authentication_required")
        candidate = authorization[7:]
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,128}", candidate):
            raise ServiceError(401, "authentication_required")
        workspace = None
        for name, credential in app.state.tokens.items():
            if compare_digest(candidate, credential):
                workspace = name
        if workspace is None:
            raise ServiceError(401, "authentication_required")
        with app.state.lock:
            queue = app.state.rates[workspace]
            now = monotonic()
            while queue and now - queue[0] >= 60:
                queue.popleft()
            if len(queue) >= 240:
                raise ServiceError(429, "workspace_rate_limit")
            queue.append(now)
        return workspace

    # Dependencies derive all data paths from the authenticated workspace.
    auth = Depends(identity)

    async def call(fn, *args):
        return await app.state.executor.call(fn, *args, timeout=app.state.deadline)

    @app.get("/")
    @app.get("/health")
    async def health():
        return {"status": "alive"}

    def model_probe():
        if not app.state.readiness_lock.acquire(blocking=False):
            raise ServiceError(503, "runtime_warming")
        try:
            probe_resources()
        finally:
            app.state.readiness_lock.release()

    def probe_resources():
        with app.state.store.db() as db:
            db.execute("SELECT 1 FROM live LIMIT 1")
        if readiness:
            readiness()
        else:
            from .services.vector_store import get_embedding_model
            from .services.reranker import _get_model

            get_embedding_model()
            _get_model()

    @app.get("/ready")
    async def ready():
        try:
            await call(model_probe)
        except Exception as exc:
            raise ServiceError(503, "runtime_not_ready") from exc
        return {"status": "ready"}

    def authorize_metrics(workspace):
        owner = os.getenv("DOCQUERY_METRICS_WORKSPACE")
        if (owner and workspace != owner) or (not owner and len(app.state.tokens) > 1):
            raise ServiceError(403, "metrics_access_denied")

    def executor_snapshot():
        executor = app.state.executor
        with executor.lock:
            return dict(executor.queue) | {
                "inflight": executor.inflight,
                "capacity": executor.capacity,
            }

    @app.get("/metrics")
    async def metrics(request: Request, workspace: str = auth):
        request.state.operation = "metrics"
        authorize_metrics(workspace)
        queue = executor_snapshot()
        lines = app.state.telemetry.prometheus()
        lines.extend(f"docquery_process_{k} {v}" for k, v in resources().items())
        lines.extend(
            [
                f"docquery_request_queue_seconds_sum {queue.get('seconds', 0)}",
                f"docquery_request_inflight {queue['inflight']}",
                f"docquery_request_capacity {queue['capacity']}",
                f"docquery_provider_calls_total {app.state.provider.calls}",
            ]
        )
        return PlainTextResponse(
            "\n".join(lines) + "\n", media_type="text/plain; version=0.0.4"
        )

    @app.get("/v1/ops/telemetry")
    async def operational_snapshot(request: Request, workspace: str = auth):
        request.state.operation = "telemetry"
        authorize_metrics(workspace)
        return app.state.telemetry.snapshot() | dict(
            executor=executor_snapshot(),
            resources=resources(),
        )

    @app.post(
        "/v1/documents",
        status_code=201,
        response_model=DocumentRecord,
        response_model_exclude_none=True,
    )
    async def upload(
        request: Request,
        x_filename: Annotated[str, Header(max_length=124)],
        workspace: str = auth,
    ):
        request.state.operation = "upload"
        if request.headers.get("content-type", "").split(";")[0] != "application/pdf":
            raise ServiceError(415, "pdf_content_type_required")
        try:
            data = await asyncio.wait_for(request.body(), timeout=app.state.deadline)
        except TimeoutError as exc:
            raise ServiceError(408, "upload_deadline") from exc
        await call(consume, data, x_filename)
        return await call(app.state.store.document, workspace, x_filename, data)

    @app.get("/v1/documents", response_model=list[DocumentRecord])
    async def listing(workspace: str = auth):
        return await call(app.state.store.listing, workspace)

    @app.get("/v1/evidence/{evidence_id}")
    async def citation(
        evidence_id: Annotated[
            str,
            StringConstraints(
                min_length=1, max_length=180, pattern=r"^[A-Za-z0-9_:-]+$"
            ),
        ],
        workspace: str = auth,
    ):
        from .answers import evidence_record

        return await call(evidence_record, app.state.store, workspace, evidence_id)

    @app.post("/v1/index", status_code=202, response_model=JobRecord)
    async def indexing(workspace: str = auth):
        return await call(app.state.store.start, workspace)

    @app.delete(
        "/v1/documents/{document_id}", status_code=202, response_model=JobRecord
    )
    async def delete_document(document_id: DocumentId, workspace: str = auth):
        return await call(app.state.store.start, workspace, document_id)

    @app.get("/v1/jobs/{job_id}", response_model=JobRecord)
    async def job(job_id: JobId, workspace: str = auth):
        return await call(app.state.store.job, workspace, job_id)

    @app.delete("/v1/jobs/{job_id}", response_model=JobRecord)
    async def cancel(job_id: JobId, workspace: str = auth):
        return await call(app.state.store.cancel, workspace, job_id)

    async def query(request, body, workspace, operation):
        if request.state.operation != "answer_stream":
            request.state.operation = operation
        if body.external and (operation != "answer" or not body.consent):
            raise ServiceError(422, "external_consent_required")
        result = await call(
            query_workspace,
            app.state.store,
            workspace,
            body,
            operation,
            app.state.provider,
        )
        if operation != "retrieve" and result["status"] in (
            "answered",
            "insufficient",
            "degraded",
        ):
            telemetry.observe("answer_" + result["status"], items=1)
        return result

    def endpoint(operation):
        async def handle(request: Request, body: Query, workspace: str = auth):
            return await query(request, body, workspace, operation)

        return handle

    for operation in ("retrieve", "answer", "compare", "summarize", "extract", "table"):
        app.add_api_route(
            f"/v1/{operation}",
            endpoint(operation),
            methods=["POST"],
            name=operation,
            response_model=AnswerRecord,
            response_model_exclude_none=True,
        )

    @app.post("/v1/answer/stream")
    async def answer_stream(request: Request, body: Query, workspace: str = auth):
        request.state.operation = "answer_stream"

        async def events():
            started = perf_counter()
            try:
                yield 'event: status\ndata: {"status":"processing","verified":false}\n\n'
                result = await query(request, body, workspace, "answer")
            except (asyncio.CancelledError, GeneratorExit):
                telemetry.observe("stream_cancelled", perf_counter() - started)
                raise
            except ServiceError as exc:
                telemetry.observe("stream_error", perf_counter() - started)
                yield f"event: error\ndata: {json.dumps(dict(code=exc.code, request_id=request.state.request_id))}\n\n"
            except Exception:
                telemetry.observe("stream_error", perf_counter() - started)
                yield 'event: error\ndata: {"code":"internal_error"}\n\n'
            else:
                telemetry.observe("stream_complete", perf_counter() - started)
                yield f"event: final\ndata: {json.dumps(result)}\n\n"

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
