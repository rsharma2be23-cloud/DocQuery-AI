"""Persistent workspace state and single-owner, bounded indexing."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
from shutil import rmtree
import sqlite3
from threading import BoundedSemaphore, Event, RLock
from time import perf_counter, time
from uuid import uuid4

from filelock import FileLock

from .services import ingest, config, telemetry, snapshots
from contextvars import copy_context

LOG = logging.getLogger("docquery.index")


class ServiceError(Exception):
    def __init__(self, status, code):
        super().__init__(code)
        self.status = status
        self.code = code


class Workspaces:
    def __init__(self, root, workers=1, index_seconds=180, max_documents=20):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner = FileLock(str(self.root / "owner.lock"), timeout=0)
        self.owner.acquire()
        self.db_path = self.root / "state.sqlite3"
        self.index_seconds = index_seconds
        self.max_documents = max_documents
        self.lock = RLock()
        self.workspace_locks = {}
        self.retrieval_views = OrderedDict()
        self.shared = os.getenv("DOCQUERY_READERS", "shared") != "serial"
        self.clients = snapshots.Clients() if self.shared else None
        self.stop = Event()
        self.slots = BoundedSemaphore(workers + 2)
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="pdf-index")
        try:
            with self.db() as db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS documents (
                        workspace TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL,
                        payload BLOB NOT NULL, PRIMARY KEY (workspace,id));
                    CREATE TABLE IF NOT EXISTS live (
                        workspace TEXT PRIMARY KEY, generation TEXT NOT NULL);
                    CREATE TABLE IF NOT EXISTS jobs (
                        workspace TEXT NOT NULL, id TEXT PRIMARY KEY, state TEXT NOT NULL,
                        action TEXT NOT NULL, target TEXT, stage TEXT NOT NULL,
                        created REAL NOT NULL, updated REAL NOT NULL, error TEXT);
                    CREATE INDEX IF NOT EXISTS jobs_workspace ON jobs(workspace, state);
                """)
                db.execute(
                    "UPDATE jobs SET state='failed',error='interrupted',stage='finished' WHERE state IN ('queued','running','cancelling')"
                )
                live = {
                    (r["workspace"], r["generation"])
                    for r in db.execute("SELECT * FROM live")
                }
            for path in self.root.glob("indexes/*/*"):
                if (path.parent.name, path.name) not in live:
                    self.purge(path)
            with self.db() as db:
                db.execute(
                    "UPDATE jobs SET state='succeeded',stage='finished',error='cleanup_interrupted',updated=? WHERE state='cleaning'",
                    (time(),),
                )
        except BaseException:
            self.pool.shutdown()
            self.owner.release()
            raise

    @contextmanager
    def db(self):
        conn = sqlite3.connect(self.db_path, timeout=3)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA secure_delete=ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def close(self):
        self.stop.set()
        self.pool.shutdown(wait=True)
        for gate in self.workspace_locks.values():
            with gate.publish():
                pass  # Drain requests whose native branches outlived a deadline.
        if self.clients:
            self.clients.close()
        self.owner.release()

    def location(self, workspace, index):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", workspace) or not re.fullmatch(
            r"[0-9a-f]{32}", index
        ):
            raise ServiceError(503, "invalid_storage_state")
        return self.root / "indexes" / workspace / index

    def guard(self, workspace):
        with self.lock:
            return self.workspace_locks.setdefault(workspace, snapshots.Readers())

    def document(self, workspace, name, payload):
        from hashlib import sha256

        doc_id = sha256(payload).hexdigest()
        with self.guard(workspace).publish(), self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute(
                "SELECT 1 FROM documents WHERE workspace=? AND id=?",
                (workspace, doc_id),
            ).fetchone():
                raise ServiceError(409, "duplicate_document")
            if (
                db.execute(
                    "SELECT count(*) FROM documents WHERE workspace=?", (workspace,)
                ).fetchone()[0]
                >= self.max_documents
            ):
                raise ServiceError(409, "workspace_document_limit")
            db.execute(
                "INSERT INTO documents VALUES (?,?,?,?)",
                (workspace, doc_id, name, payload),
            )
        return dict(id=doc_id, name=name)

    def listing(self, workspace):
        with self.db() as db:
            rows = [
                dict(r)
                for r in db.execute(
                    "SELECT id,name,length(payload) AS bytes FROM documents WHERE workspace=? ORDER BY name,id",
                    (workspace,),
                )
            ]
        return rows

    def live_id(self, workspace, db):
        row = db.execute(
            "SELECT generation FROM live WHERE workspace=?", (workspace,)
        ).fetchone()
        return row[0] if row else None

    def state(self, workspace, index):
        try:
            directory = self.location(workspace, index)
            with (directory / "snapshot.json").open(encoding="utf8") as file:
                data = json.load(file)
            data["index_directory"] = str(directory)
            return data
        except (OSError, ValueError, TypeError) as exc:
            raise ServiceError(503, "index_unavailable") from exc

    def retrieval_state(self, workspace, index):
        """Only /retrieve needs this view. Store no passage text or query data."""
        directory = self.location(workspace, index)
        try:
            stat = (directory / "snapshot.json").stat()
        except OSError as exc:
            raise ServiceError(503, "index_unavailable") from exc
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        with self.lock:
            entry = self.retrieval_views.get(directory)
        if entry is None or entry[0] != stamp:
            data = self.state(workspace, index)
            allowed = {
                m["document_id"]: m["document_name"] for m in data["all_metadatas"]
            }
            entry = (stamp, tuple(allowed.items()))
            if len(allowed) <= self.max_documents:
                with self.lock:
                    self.retrieval_views[directory] = entry
                    if len(self.retrieval_views) > 8:
                        self.retrieval_views.popitem(last=False)
        return {
            "index_directory": str(directory),
            "all_metadatas": [
                dict(document_id=key, document_name=name) for key, name in entry[1]
            ],
        }

    @contextmanager
    def snapshot(self, workspace, *, retrieval_only=False):
        started = perf_counter()
        gate = self.guard(workspace)
        with gate.read(self.clients):
            telemetry.observe("snapshot_wait", perf_counter() - started)
            with self.db() as db:
                index = self.live_id(workspace, db)
            if index is None:
                raise ServiceError(409, "index_required")
            with telemetry.stage("snapshot_load"):
                if (
                    retrieval_only
                    and os.getenv("DOCQUERY_RETRIEVAL_VIEW", "on") == "on"
                ):
                    snapshot = self.retrieval_state(workspace, index)
                else:
                    snapshot = self.state(workspace, index)
            yield index, snapshot

    def job(self, workspace, job_id):
        with self.db() as db:
            row = db.execute(
                "SELECT id,state,action,stage,created,updated,error FROM jobs WHERE workspace=? AND id=?",
                (workspace, job_id),
            ).fetchone()
        if row is None:
            raise ServiceError(404, "job_not_found")
        return dict(row)

    def start(self, workspace, target=None):
        if self.stop.is_set() or not self.slots.acquire(blocking=False):
            raise ServiceError(429, "index_queue_full")
        job_id = uuid4().hex
        try:
            with self.db() as db:
                db.execute("BEGIN IMMEDIATE")
                if db.execute(
                    "SELECT 1 FROM jobs WHERE workspace=? AND state IN ('queued','running','cancelling','cleaning')",
                    (workspace,),
                ).fetchone():
                    raise ServiceError(409, "index_job_active")
                if (
                    target
                    and not db.execute(
                        "SELECT 1 FROM documents WHERE workspace=? AND id=?",
                        (workspace, target),
                    ).fetchone()
                ):
                    raise ServiceError(404, "document_not_found")
                now = time()
                db.execute(
                    "INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        workspace,
                        job_id,
                        "queued",
                        "delete" if target else "index",
                        target,
                        "queued",
                        now,
                        now,
                        None,
                    ),
                )
            enqueued = perf_counter()

            def execute():
                telemetry.observe("index_queue", perf_counter() - enqueued)
                self.run(workspace, job_id, target)

            task = self.pool.submit(copy_context().run, execute)
        except BaseException:
            self.slots.release()
            raise
        task.add_done_callback(lambda _: self.slots.release())
        return self.job(workspace, job_id)

    def cancel(self, workspace, job_id):
        with self.db() as db:
            changed = db.execute(
                "UPDATE jobs SET state='cancelling',updated=? WHERE workspace=? AND id=? AND state IN ('queued','running')",
                (time(), workspace, job_id),
            ).rowcount
        result = self.job(workspace, job_id)
        if not changed and result["state"] not in {"cancelled", "cancelling"}:
            raise ServiceError(409, "job_finished")
        return result

    def purge(self, path):
        with self.lock:
            self.retrieval_views.pop(path, None)
        if path.exists():
            from .services import bm25, cache

            cache.evict_generation(path)
            if self.clients:
                self.clients.close(str(path / Path(config.DB_DIR).name))
            bm25._invalidate_cache(path / Path(config.BM25_INDEX_DIR).name)
            try:
                rmtree(path)
            except OSError:
                return False
        return True

    def run(self, workspace, job_id, target):
        token = config.private_request.set(True)
        try:
            self._run(workspace, job_id, target)
        finally:
            config.private_request.reset(token)

    def _run(self, workspace, job_id, target):
        directory = self.location(workspace, job_id)
        started = perf_counter()
        published = False

        def progress(message):
            # Only stage names enter job metadata.
            state = self.job(workspace, job_id)["state"]
            if state == "cancelling" or self.stop.is_set():
                raise ServiceError(409, "cancelled")
            if perf_counter() - started > self.index_seconds:
                raise ServiceError(504, "index_deadline")
            stage = (
                "building_index" if message.startswith("Indexing") else "processing_pdf"
            )
            with self.db() as db:
                db.execute(
                    "UPDATE jobs SET stage=?,updated=? WHERE id=?",
                    (stage, time(), job_id),
                )

        try:
            with self.db() as db:
                db.execute(
                    "UPDATE jobs SET state='running',updated=? WHERE id=? AND state='queued'",
                    (time(), job_id),
                )
                previous = self.live_id(workspace, db)
                rows = db.execute(
                    "SELECT id,name FROM documents WHERE workspace=? ORDER BY name,id",
                    (workspace,),
                ).fetchall()
            progress("Processing")

            def files():
                for row in rows:
                    if row["id"] == target:
                        continue
                    progress("Processing")
                    with self.db() as db:
                        payload = db.execute(
                            "SELECT payload FROM documents WHERE workspace=? AND id=?",
                            (workspace, row["id"]),
                        ).fetchone()[0]
                    upload = BytesIO(payload)
                    upload.name = row["name"]
                    yield upload

            has_docs = any(r["id"] != target for r in rows)
            if has_docs:
                # At most one job can run per workspace. Reuse only that workspace's
                # live generation. Build fresh lexical statistics in every case.
                options = {}
                if previous and os.getenv("DOCQUERY_INCREMENTAL", "on") != "off":
                    try:
                        options["previous"] = self.state(workspace, previous)
                    except ServiceError:
                        pass  # A rebuild must be able to repair a lost snapshot.
                with telemetry.stage("index_build"):
                    snapshot = ingest.prepare(
                        files(),
                        progress,
                        directory=directory,
                        allow_vision=False,
                        **options,
                    )
                snapshot.pop("index_directory")
                (directory / "snapshot.json").write_text(
                    json.dumps(snapshot, allow_nan=False), encoding="utf8"
                )
            with (
                telemetry.stage("index_publish"),
                self.guard(workspace).publish(),
                self.db() as db,
            ):
                db.execute("BEGIN IMMEDIATE")
                current = db.execute(
                    "SELECT state FROM jobs WHERE id=?", (job_id,)
                ).fetchone()[0]
                if current == "cancelling" or self.stop.is_set():
                    raise ServiceError(409, "cancelled")
                if perf_counter() - started > self.index_seconds:
                    raise ServiceError(504, "index_deadline")
                if target:
                    db.execute(
                        "DELETE FROM documents WHERE workspace=? AND id=?",
                        (workspace, target),
                    )
                if has_docs:
                    db.execute(
                        "INSERT OR REPLACE INTO live VALUES (?,?)", (workspace, job_id)
                    )
                else:
                    db.execute("DELETE FROM live WHERE workspace=?", (workspace,))
                db.execute(
                    "UPDATE jobs SET state='cleaning',stage='cleanup',updated=? WHERE id=?",
                    (time(), job_id),
                )
            published = True
            obsolete = (
                [path for path in directory.parent.glob("*") if path.name != job_id]
                if target
                else [self.location(workspace, previous)]
                if previous
                else []
            )
            incomplete = any([not self.purge(path) for path in obsolete])
            with self.db() as db:
                db.execute(
                    "UPDATE jobs SET state='succeeded',stage='finished',updated=?,error=? WHERE id=?",
                    (
                        time(),
                        "previous_generation_cleanup_pending" if incomplete else None,
                        job_id,
                    ),
                )
            telemetry.observe("index_success", perf_counter() - started, 1)
        except Exception as exc:
            code = exc.code if isinstance(exc, ServiceError) else "indexing_failed"
            if code == "indexing_failed":
                LOG.warning("index_failed type=%s", type(exc).__name__)
            state = "cancelled" if code == "cancelled" else "failed"
            if not published:
                self.purge(directory)
            with self.db() as db:
                db.execute(
                    "UPDATE jobs SET state=?,stage='finished',updated=?,error=? WHERE id=?",
                    (state, time(), code, job_id),
                )
            telemetry.observe(
                "index_cancelled" if state == "cancelled" else "index_failed",
                perf_counter() - started,
                1,
            )
