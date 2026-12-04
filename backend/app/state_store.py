"""Cross-instance shared state: live-call mirror and learned intents.

Why this exists
---------------
`live_calls` in app.main is per-process memory. The realtime dashboard and
the relearning loop both need state that survives instance count > 1, so
call state and learned intents are mirrored to a shared store.

Why two backends
----------------
The plan called for Firestore, but database creation is denied for the
available account (roles/editor blocked at the org level, 2026-08-29), so
the default backend stores one JSON object per document in the campaigns
GCS bucket, which the Cloud Run service account can already write. One
object per document means plain overwrites -- no read-modify-write races
between instances (the failure mode that ruled out a single shared JSON
file). Set VOXA_STATE_BACKEND=firestore (plus VOXA_FIRESTORE_DB) once a
project owner has created the database; nothing else changes.

Latency rule
------------
Writes go through a background thread via enqueue_put() and must never
block a live turn. Reads are for the dashboard and TTL caches only --
never on the turn path.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional

logger = logging.getLogger("voxa.state_store")

STATE_BACKEND = os.getenv("VOXA_STATE_BACKEND", "gcs").strip().lower()
STATE_GCS_BUCKET = os.getenv(
    "VOXA_STATE_GCS_BUCKET", "proj-go2market-dev-voxa-campaigns"
)
STATE_GCS_PREFIX = os.getenv("VOXA_STATE_GCS_PREFIX", "state")
FIRESTORE_DB = os.getenv("VOXA_FIRESTORE_DB", "(default)")

# Per-doc cache sizing. The dashboard window can span several thousand call
# docs; a cap below the window size caused wholesale clear() thrash where
# every poll re-downloaded everything (30-100s refreshes). Cap must exceed
# the largest expected window, and eviction must be incremental.
DOC_CACHE_MAX = max(
    1000, int(os.getenv("VOXA_STATE_DOC_CACHE_MAX", "16000"))
)


class GCSStateStore:
    """One JSON object per document under gs://<bucket>/<prefix>/<collection>/."""

    def __init__(self, bucket_name: str, prefix: str):
        from google.cloud import storage

        self._client = storage.Client()
        self._bucket = self._client.bucket(bucket_name)
        self._prefix = prefix.strip("/")
        # blob name -> (generation, parsed doc). The dashboard polls every
        # couple of seconds; without this every poll would re-download
        # every document instead of only the ones that changed.
        self._doc_cache: Dict[str, Any] = {}
        self._doc_cache_lock = threading.Lock()

    def _object_name(self, collection: str, doc_id: str) -> str:
        safe_id = str(doc_id).replace("/", "_")
        return f"{self._prefix}/{collection}/{safe_id}.json"

    def put(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None:
        blob = self._bucket.blob(self._object_name(collection, doc_id))
        blob.upload_from_string(
            json.dumps(data, ensure_ascii=False),
            content_type="application/json",
        )

    def get(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        blob = self._bucket.blob(self._object_name(collection, doc_id))
        try:
            payload = blob.download_as_bytes()
        except Exception:
            return None
        try:
            return json.loads(payload.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None

    def list_docs(
        self,
        collection: str,
        updated_within_seconds: Optional[float] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        prefix = f"{self._prefix}/{collection}/"
        cutoff = (
            time.time() - updated_within_seconds
            if updated_within_seconds
            else None
        )
        docs: List[Dict[str, Any]] = []
        for blob in self._client.list_blobs(self._bucket, prefix=prefix):
            if cutoff is not None:
                updated = blob.updated.timestamp() if blob.updated else 0.0
                if updated < cutoff:
                    continue
            generation = getattr(blob, "generation", None)
            with self._doc_cache_lock:
                cached = self._doc_cache.get(blob.name)
            if cached is not None and cached[0] == generation:
                docs.append(cached[1])
            else:
                try:
                    doc = json.loads(
                        blob.download_as_bytes().decode("utf-8")
                    )
                except Exception:
                    continue
                with self._doc_cache_lock:
                    self._doc_cache[blob.name] = (generation, doc)
                    if len(self._doc_cache) > DOC_CACHE_MAX:
                        # Evict the oldest-inserted tenth instead of
                        # clearing everything: clear() forced every
                        # subsequent poll to re-download the full window.
                        evict = max(1, DOC_CACHE_MAX // 10)
                        for name in list(self._doc_cache)[:evict]:
                            self._doc_cache.pop(name, None)
                docs.append(doc)
            if len(docs) >= limit:
                break
        return docs

    def delete(self, collection: str, doc_id: str) -> bool:
        blob = self._bucket.blob(self._object_name(collection, doc_id))
        try:
            blob.delete()
            return True
        except Exception:
            return False


class FirestoreStateStore:
    """Firestore backend; requires the database to exist and
    roles/datastore.user on the runtime service account."""

    def __init__(self, database: str):
        from google.cloud import firestore

        self._client = firestore.Client(database=database)

    def put(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None:
        self._client.collection(collection).document(str(doc_id)).set(data)

    def get(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        snap = self._client.collection(collection).document(str(doc_id)).get()
        return snap.to_dict() if snap.exists else None

    def list_docs(
        self,
        collection: str,
        updated_within_seconds: Optional[float] = None,
        limit: int = 500,
    ) -> List[Dict[str, Any]]:
        query = self._client.collection(collection)
        if updated_within_seconds:
            cutoff = time.time() - updated_within_seconds
            query = query.where("updated_at", ">=", cutoff)
        return [snap.to_dict() for snap in query.limit(limit).stream()]

    def delete(self, collection: str, doc_id: str) -> bool:
        self._client.collection(collection).document(str(doc_id)).delete()
        return True


_store_lock = threading.Lock()
_store: Any = None
_store_failed = False


def get_state_store() -> Any:
    """Lazily build the configured backend; None if construction failed."""

    global _store, _store_failed
    if STATE_BACKEND == "local":
        return None
    if _store is not None or _store_failed:
        return _store
    with _store_lock:
        if _store is not None or _store_failed:
            return _store
        try:
            if STATE_BACKEND == "firestore":
                _store = FirestoreStateStore(FIRESTORE_DB)
            else:
                _store = GCSStateStore(STATE_GCS_BUCKET, STATE_GCS_PREFIX)
            logger.info(
                "State store ready: backend=%s", type(_store).__name__
            )
        except Exception:
            # State mirroring is telemetry; the voice path must survive
            # a missing bucket/database.
            logger.exception("State store init failed; mirroring disabled")
            _store_failed = True
    return _store


# Coalescing multi-writer: one GCS PUT takes ~50-100 ms, so a single writer
# thread caps out near 15 writes/sec — nowhere near enough once hundreds of
# concurrent calls each mirror live_calls + sessions per event. Pending
# writes are keyed by (collection, doc_id) so a burst of events for one call
# collapses to the newest document (last write wins, same as GCS ordering),
# and several threads drain the map in parallel.
_STATE_WRITER_THREADS = max(
    1, int(os.getenv("VOXA_STATE_WRITER_THREADS", "8"))
)
_STATE_PENDING_MAX = max(
    1000, int(os.getenv("VOXA_STATE_PENDING_MAX", "20000"))
)

_pending_writes: Dict[tuple, Dict[str, Any]] = {}
_pending_order: List[tuple] = []
_pending_cond = threading.Condition()
_writer_started = threading.Event()


def _writer_loop() -> None:
    while True:
        with _pending_cond:
            while not _pending_order:
                _pending_cond.wait()
            key = _pending_order.pop(0)
            data = _pending_writes.pop(key, None)
        if data is None:
            continue
        collection, doc_id = key
        try:
            store = get_state_store()
            if store is not None:
                store.put(collection, doc_id, data)
        except Exception as exc:
            logger.warning(
                "State write failed collection=%s doc=%s: %s",
                collection,
                doc_id,
                exc,
            )


def enqueue_put(collection: str, doc_id: str, data: Dict[str, Any]) -> None:
    """Fire-and-forget write; never blocks, drops on overflow."""

    if not _writer_started.is_set():
        with _store_lock:
            if not _writer_started.is_set():
                for index in range(_STATE_WRITER_THREADS):
                    threading.Thread(
                        target=_writer_loop,
                        name=f"voxa-state-writer-{index}",
                        daemon=True,
                    ).start()
                _writer_started.set()

    key = (collection, str(doc_id))
    with _pending_cond:
        if key in _pending_writes:
            _pending_writes[key] = dict(data)
            return
        if len(_pending_order) >= _STATE_PENDING_MAX:
            logger.warning(
                "State write queue full; dropping doc %s/%s",
                collection,
                doc_id,
            )
            return
        _pending_writes[key] = dict(data)
        _pending_order.append(key)
        _pending_cond.notify()
