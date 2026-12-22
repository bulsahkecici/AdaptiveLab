"""Keeps the in-process state of several API processes in step.

Every process caches policies, drift monitors, and guardrail counters. One process only needs
a lock between threads. With `REDIS_URL` set, the lock is shared, and each cached item carries
a version in Redis. A process that finds a different version drops its copy.

The version changes before the database commit. If a process dies right after the commit, the
others still see a new version and rebuild from the database, so no update is lost.
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

try:
    import redis
except ImportError:  # pragma: no cover
    redis = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

PREFIX = "adaptivelab"
LOCK_SECONDS = 30
WAIT_SECONDS = 10


class StateUnavailable(RuntimeError):
    """The shared state cannot be reached or is busy. The API answers 503."""


class LocalCoordinator:
    """One process: a lock, and nothing to compare with."""

    shared = False

    def __init__(self) -> None:
        self._thread_lock = threading.Lock()

    @contextmanager
    def lock(self) -> Iterator[None]:
        with self._thread_lock:
            yield

    def changed(self, name: str) -> bool:
        return False

    def load(self, name: str) -> Any | None:
        return None

    def before_commit(self, *names: str) -> None: ...

    def store(self, name: str, value: Any) -> None: ...

    def forget(self) -> None: ...


class RedisCoordinator(LocalCoordinator):
    shared = True

    def __init__(self, client: Any) -> None:
        super().__init__()
        self._client = client
        self._seen: dict[str, str] = {}
        self._lock: Any = None

    @classmethod
    def from_url(cls, url: str) -> RedisCoordinator:
        if redis is None:
            raise RuntimeError("REDIS_URL is set, but the redis package is not installed")
        return cls(redis.Redis.from_url(url, decode_responses=True, socket_timeout=5))

    @contextmanager
    def lock(self) -> Iterator[None]:
        with self._thread_lock:
            self._lock = self._client.lock(f"{PREFIX}:lock", timeout=LOCK_SECONDS, blocking_timeout=WAIT_SECONDS)
            with _reachable():
                if not self._lock.acquire():
                    raise StateUnavailable("another process holds the shared state")
            try:
                yield
            finally:
                try:
                    self._lock.release()
                except redis.RedisError:
                    logger.warning("the shared lock was not released and will expire on its own", exc_info=True)

    def changed(self, name: str) -> bool:
        """True once after another process updated this item."""
        with _reachable():
            version = self._client.hget(f"{PREFIX}:versions", name)
        same = version is not None and self._seen.get(name) == version
        self._seen[name] = version or ""
        return not same

    def load(self, name: str) -> Any | None:
        with _reachable():
            text = self._client.get(f"{PREFIX}:state:{name}")
        return None if text is None else json.loads(text)

    def before_commit(self, *names: str) -> None:
        with _reachable():
            if not self._lock.owned():
                raise StateUnavailable("the shared lock expired before the update was saved")
            pipe = self._client.pipeline()
            for name in names:
                self._seen[name] = uuid.uuid4().hex
                pipe.hset(f"{PREFIX}:versions", name, self._seen[name])
                pipe.delete(f"{PREFIX}:state:{name}")
            pipe.execute()

    def store(self, name: str, value: Any) -> None:
        """Share a value that is slow to rebuild. Losing it only costs time."""
        try:
            self._client.set(f"{PREFIX}:state:{name}", json.dumps(value))
        except redis.RedisError:
            pass

    def forget(self) -> None:
        self._seen.clear()


@contextmanager
def _reachable() -> Iterator[None]:
    try:
        yield
    except redis.RedisError as exc:
        raise StateUnavailable("the shared state in Redis cannot be reached") from exc
