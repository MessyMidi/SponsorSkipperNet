"""Platform-neutral JSONL dataset manifest schema & validator for SponsorSkipperNet.

Standard JSONL format (one JSON object per line):
{
  "video_id": "sample_0001",
  "creator_id": "creator_42",
  "duration": 612.4,
  "audio_path": "audio/sample_0001.opus",
  "stratum": "pos_sponsor",
  "segments": [
    {"category": "sponsor", "start": 124.5, "end": 188.0, "confidence": 1.0, "votes": 3, "locked": 0, "support": 2}
  ]
}

Fields:
  - video_id (str, required): Unique media identifier (also used to locate `<video_id>.npz`).
  - creator_id (str, optional): Channel/creator identifier used for strict creator-disjoint GroupSplit.
  - duration (float, required): Total media duration in seconds.
  - audio_path (str, optional): Local audio/video path relative to manifest directory (or absolute).
  - stratum (str, optional): Sampling stratum (e.g. "pos_sponsor", "neg_clean", "neg_hard_downvoted").
  - segments (list[dict], required): Ground-truth intervals with keys:
      category in {"sponsor", "selfpromo", "interaction", "intro", "outro"},
      start (float sec), end (float sec), optional confidence / votes / locked / support.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.model import CATEGORIES

VALID_CATEGORIES = frozenset(CATEGORIES)
SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass
class ManifestRecord:
    video_id: str
    creator_id: str
    duration: float
    audio_path: Path | None
    stratum: str
    segments: list[dict[str, Any]]


def sanitize_video_id(video_id: str) -> str:
    cleaned = SAFE_ID_RE.sub("_", video_id.strip())
    return cleaned or "unknown"


def is_bogus_segment(seg: dict[str, Any], duration: float) -> bool:
    """Filter malformed or full-video crowd labels (e.g. >85% duration sponsor spam)."""
    cat = str(seg.get("category", "")).strip().lower()
    if cat not in VALID_CATEGORIES:
        return True
    try:
        start = float(seg["start"])
        end = float(seg["end"])
    except (KeyError, TypeError, ValueError):
        return True
    if not (end > start >= 0.0):
        return True
    span = end - start
    if span < 1.0:
        return True
    if duration > 0.0 and cat in ("sponsor", "selfpromo") and span >= 0.85 * duration:
        return True
    return False


def resolve_feature_path(features_dir: Path, video_id: str) -> Path:
    """Resolve feature `.npz` path (checks flat `<dir>/<id>.npz` and 2-level prefix shard)."""
    safe_id = sanitize_video_id(video_id)
    flat = features_dir / f"{safe_id}.npz"
    if flat.exists():
        return flat
    prefix = safe_id[:6] if len(safe_id) >= 6 else safe_id
    sharded = features_dir / prefix / f"{safe_id}.npz"
    if sharded.exists():
        return sharded
    return flat


def load_jsonl_manifest(
    manifest_path: Path,
    drop_bogus_segments: bool = True,
) -> tuple[list[ManifestRecord], dict[str, int]]:
    """Load and validate a standard JSONL dataset manifest."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    base_dir = manifest_path.parent
    records: list[ManifestRecord] = []
    stats = {"total_rows": 0, "skipped_invalid_rows": 0, "dropped_bogus_segs": 0}
    seen_ids: set[str] = set()

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            stats["total_rows"] += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {manifest_path}:{line_no}: {exc}") from exc

            video_id = str(obj.get("video_id", "")).strip()
            if not video_id or video_id in seen_ids:
                stats["skipped_invalid_rows"] += 1
                continue
            seen_ids.add(video_id)

            duration = float(obj.get("duration", 0.0) or 0.0)
            if duration < 0.0:
                stats["skipped_invalid_rows"] += 1
                continue

            creator_id = str(obj.get("creator_id", "") or "").strip()
            stratum = str(obj.get("stratum", "default") or "default").strip()

            raw_audio = obj.get("audio_path")
            audio_path: Path | None = None
            if raw_audio:
                p = Path(str(raw_audio))
                audio_path = p if p.is_absolute() else (base_dir / p)

            raw_segs = obj.get("segments", []) or []
            clean_segs: list[dict[str, Any]] = []
            for seg in raw_segs:
                if drop_bogus_segments and is_bogus_segment(seg, duration):
                    stats["dropped_bogus_segs"] += 1
                    continue
                s_val = max(0.0, float(seg["start"]))
                e_val = float(seg["end"])
                if duration > 0.0:
                    e_val = min(duration, e_val)
                if e_val <= s_val:
                    stats["dropped_bogus_segs"] += 1
                    continue
                clean_segs.append(
                    {
                        "category": str(seg["category"]).strip().lower(),
                        "start": s_val,
                        "end": e_val,
                        "confidence": float(seg.get("confidence", 1.0)),
                        "votes": int(seg.get("votes", 0) or 0),
                        "locked": int(seg.get("locked", 0) or 0),
                        "support": int(seg.get("support", 1) or 1),
                    }
                )

            records.append(
                ManifestRecord(
                    video_id=video_id,
                    creator_id=creator_id,
                    duration=duration,
                    audio_path=audio_path,
                    stratum=stratum,
                    segments=clean_segs,
                )
            )

    return records, stats


def write_jsonl_manifest(records: list[dict[str, Any]], out_path: Path) -> Path:
    """Write a list of manifest record dictionaries to JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_path
