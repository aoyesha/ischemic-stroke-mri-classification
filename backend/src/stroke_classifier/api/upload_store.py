"""Short-lived, in-memory store for uploaded cases.

An uploaded case is decoded once and kept only as preprocessed 224 x 224
slices, so the frontend can browse its slices without re-uploading the volume.
Nothing is written to disk. Entries expire after an idle timeout, are evicted
oldest-first beyond a small cap, and can be deleted explicitly. File names are
never stored.
"""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass

from stroke_classifier.data.preprocessing import SliceSample

DEFAULT_TTL_SECONDS = 15 * 60
DEFAULT_MAX_CASES = 8


@dataclass
class UploadedCase:
    upload_id: str
    samples: dict[int, SliceSample]
    has_mask: bool
    expires_at: float


class UploadStore:
    def __init__(self, ttl_seconds: int = DEFAULT_TTL_SECONDS, max_cases: int = DEFAULT_MAX_CASES) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_cases = max_cases
        self._cases: dict[str, UploadedCase] = {}
        self._lock = threading.Lock()

    def _purge_expired(self, now: float) -> None:
        for upload_id in [k for k, v in self._cases.items() if v.expires_at <= now]:
            del self._cases[upload_id]

    def put(self, samples: list[SliceSample], has_mask: bool) -> UploadedCase:
        now = time.monotonic()
        case = UploadedCase(
            upload_id=secrets.token_urlsafe(16),
            samples={s.slice_index: s for s in samples},
            has_mask=has_mask,
            expires_at=now + self.ttl_seconds,
        )
        with self._lock:
            self._purge_expired(now)
            while len(self._cases) >= self.max_cases:
                oldest = min(self._cases.values(), key=lambda c: c.expires_at)
                del self._cases[oldest.upload_id]
            self._cases[case.upload_id] = case
        return case

    def get(self, upload_id: str) -> UploadedCase | None:
        """Return the case and push its idle timeout forward, or None if unknown/expired."""

        now = time.monotonic()
        with self._lock:
            self._purge_expired(now)
            case = self._cases.get(upload_id)
            if case is not None:
                case.expires_at = now + self.ttl_seconds
            return case

    def delete(self, upload_id: str) -> bool:
        with self._lock:
            return self._cases.pop(upload_id, None) is not None


upload_store = UploadStore()


def get_upload_store() -> UploadStore:
    return upload_store
