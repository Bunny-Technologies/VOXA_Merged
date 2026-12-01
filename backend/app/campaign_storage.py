from __future__ import annotations

import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from google.cloud import storage
except Exception:  # pragma: no cover
    storage = None


logger = logging.getLogger(__name__)


def _safe_segment(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(
        r"[^A-Za-z0-9._-]+",
        "_",
        str(value or "").strip(),
    ).strip("._-")
    return cleaned[:180] or fallback


class CampaignStorageError(RuntimeError):
    """Raised when required campaign storage is unavailable."""


class CampaignStorage:
    """
    Cloud Storage-backed campaign persistence with a local cache.

    Object layout:

        <prefix>/<CAMPAIGN_ID>/compiled/latest.yaml
        <prefix>/<CAMPAIGN_ID>/compiled/version-000001.yaml
        <prefix>/<CAMPAIGN_ID>/source/version-000001.txt
        <prefix>/<CAMPAIGN_ID>/source/uploads/<timestamp>-<filename>

    When no bucket is configured, the application continues to use the local
    cache. Set REQUIRE_CLOUD_STORAGE=true in Cloud Run to prevent accidental
    startup without durable storage.
    """

    def __init__(
        self,
        *,
        bucket_name: str = "",
        prefix: str = "campaigns",
        local_compiled_dir: Path,
        local_source_dir: Path,
        require_cloud: bool = False,
    ) -> None:
        self.bucket_name = str(bucket_name or "").strip()
        self.prefix = str(prefix or "campaigns").strip(" /") or "campaigns"
        self.local_compiled_dir = Path(local_compiled_dir)
        self.local_source_dir = Path(local_source_dir)
        self.require_cloud = bool(require_cloud)

        self.local_compiled_dir.mkdir(parents=True, exist_ok=True)
        self.local_source_dir.mkdir(parents=True, exist_ok=True)

        self._client = None
        self._bucket = None

        if self.bucket_name:
            if storage is None:
                raise CampaignStorageError(
                    "google-cloud-storage is not installed, but "
                    "CAMPAIGN_STORAGE_BUCKET is configured."
                )

            try:
                self._client = storage.Client()
                self._bucket = self._client.bucket(self.bucket_name)
            except Exception as exc:
                if self.require_cloud:
                    raise CampaignStorageError(
                        f"Cloud Storage initialization failed for bucket "
                        f"'{self.bucket_name}': {exc}"
                    ) from exc

                logger.warning(
                    "Cloud Storage unavailable; using local campaign cache: %r",
                    exc,
                )
                self._client = None
                self._bucket = None

        elif self.require_cloud:
            raise CampaignStorageError(
                "CAMPAIGN_STORAGE_BUCKET is required when "
                "REQUIRE_CLOUD_STORAGE=true."
            )

    @property
    def cloud_enabled(self) -> bool:
        return self._bucket is not None

    @property
    def mode(self) -> str:
        return "gcs" if self.cloud_enabled else "local"

    def campaign_key(self, campaign_id: str) -> str:
        return _safe_segment(campaign_id, "CAMPAIGN").upper()

    def compiled_latest_object(self, campaign_id: str) -> str:
        return (
            f"{self.prefix}/{self.campaign_key(campaign_id)}"
            "/compiled/latest.yaml"
        )

    def compiled_version_object(self, campaign_id: str, version: int) -> str:
        return (
            f"{self.prefix}/{self.campaign_key(campaign_id)}"
            f"/compiled/version-{max(int(version), 1):06d}.yaml"
        )

    def source_version_object(self, campaign_id: str, version: int) -> str:
        return (
            f"{self.prefix}/{self.campaign_key(campaign_id)}"
            f"/source/version-{max(int(version), 1):06d}.txt"
        )

    def original_upload_object(self, campaign_id: str, filename: str) -> str:
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        safe_name = _safe_segment(filename, "campaign-upload.bin")
        return (
            f"{self.prefix}/{self.campaign_key(campaign_id)}"
            f"/source/uploads/{stamp}-{safe_name}"
        )

    def gs_uri(self, object_name: str) -> str:
        if not self.bucket_name:
            return ""
        return f"gs://{self.bucket_name}/{object_name}"

    def references(
        self,
        campaign_id: str,
        version: int,
    ) -> Dict[str, str]:
        latest = self.compiled_latest_object(campaign_id)
        versioned = self.compiled_version_object(campaign_id, version)
        source = self.source_version_object(campaign_id, version)
        return {
            "mode": self.mode,
            "bucket": self.bucket_name,
            "compiled_latest_object": latest,
            "compiled_version_object": versioned,
            "source_object": source,
            "compiled_latest_uri": self.gs_uri(latest),
            "compiled_version_uri": self.gs_uri(versioned),
            "source_uri": self.gs_uri(source),
        }

    def upload_text(
        self,
        object_name: str,
        text: str,
        *,
        content_type: str,
    ) -> str:
        if not self.cloud_enabled:
            return ""

        blob = self._bucket.blob(object_name)
        blob.upload_from_string(
            str(text),
            content_type=content_type,
        )
        return self.gs_uri(object_name)

    def upload_bytes(
        self,
        object_name: str,
        content: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        if not self.cloud_enabled:
            return ""

        blob = self._bucket.blob(object_name)
        blob.upload_from_string(
            bytes(content),
            content_type=content_type,
        )
        return self.gs_uri(object_name)

    def download_text(self, object_name: str) -> Optional[str]:
        if not self.cloud_enabled or not object_name:
            return None

        blob = self._bucket.blob(object_name)
        if not blob.exists():
            return None
        return blob.download_as_text(encoding="utf-8")

    def download_bytes(self, object_name: str) -> Optional[bytes]:
        if not self.cloud_enabled or not object_name:
            return None
        blob = self._bucket.blob(object_name)
        if not blob.exists():
            return None
        return bytes(blob.download_as_bytes())

    def object_exists(self, object_name: str) -> bool:
        if not self.cloud_enabled or not object_name:
            return False
        return bool(self._bucket.blob(object_name).exists())

    def list_objects(self, prefix: str, limit: int = 1000) -> List[str]:
        if not self.cloud_enabled or not prefix:
            return []
        return [
            str(blob.name)
            for blob in self._client.list_blobs(
                self._bucket,
                prefix=prefix,
                max_results=max(1, min(int(limit), 5000)),
            )
        ]

    def save_campaign(
        self,
        *,
        campaign_id: str,
        version: int,
        yaml_text: str,
        source_text: str,
    ) -> Dict[str, str]:
        refs = self.references(campaign_id, version)

        if self.cloud_enabled:
            # Preserve the immutable version first, then update latest.
            self.upload_text(
                refs["compiled_version_object"],
                yaml_text,
                content_type="application/yaml; charset=utf-8",
            )
            self.upload_text(
                refs["source_object"],
                source_text,
                content_type="text/plain; charset=utf-8",
            )
            self.upload_text(
                refs["compiled_latest_object"],
                yaml_text,
                content_type="application/yaml; charset=utf-8",
            )

        return refs

    def save_original_upload(
        self,
        *,
        campaign_id: str,
        filename: str,
        content: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        object_name = self.original_upload_object(campaign_id, filename)
        return self.upload_bytes(
            object_name,
            content,
            content_type=content_type or "application/octet-stream",
        )

    def get_latest_yaml(self, campaign_id: str) -> Optional[str]:
        return self.download_text(
            self.compiled_latest_object(campaign_id)
        )

    def get_source_text(
        self,
        campaign_id: str,
        version: int,
    ) -> Optional[str]:
        return self.download_text(
            self.source_version_object(campaign_id, version)
        )

    def list_latest_yaml(self) -> List[Tuple[str, str]]:
        """Return (campaign_id, YAML text) for every latest campaign object."""
        if not self.cloud_enabled:
            return []

        prefix = f"{self.prefix}/"
        results: List[Tuple[str, str]] = []

        for blob in self._client.list_blobs(
            self.bucket_name,
            prefix=prefix,
        ):
            if not blob.name.endswith("/compiled/latest.yaml"):
                continue

            relative = blob.name[len(prefix):]
            campaign_id = relative.split("/", 1)[0]
            results.append(
                (
                    campaign_id,
                    blob.download_as_text(encoding="utf-8"),
                )
            )

        return results

    def sync_latest_to_local(self) -> int:
        """Download latest compiled YAML objects into the local cache."""
        count = 0
        for campaign_id, yaml_text in self.list_latest_yaml():
            path = self.local_compiled_dir / f"{campaign_id}.yaml"
            temp_path = path.with_suffix(".tmp")
            temp_path.write_text(yaml_text, encoding="utf-8")
            temp_path.replace(path)
            count += 1
        return count

    def health(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "cloud_enabled": self.cloud_enabled,
            "bucket": self.bucket_name or None,
            "prefix": self.prefix,
            "required": self.require_cloud,
        }
