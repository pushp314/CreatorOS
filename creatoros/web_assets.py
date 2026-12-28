"""Safe, zero-API-key CC0/CC-BY reference image fetcher (Openverse + Wikimedia Commons).

Avoids copyrighted scraping, watermarks, login walls, and CAPTCHAs. Every downloaded image
stores a sidecar .attribution.json file recording creator, source URL, and license so you
always know whether a reference or background is cleared for commercial/social use.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
from loguru import logger

from creatoros.config import ROOT_DIR

REFS_DIR = ROOT_DIR / "assets" / "references"
USER_AGENT = "CreatorOSLocalStudio/1.0 (local research & reference tool; non-automated low-volume)"


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:36] or "ref"


def search_open_images(query: str, *, source: str = "both", limit: int = 8) -> list[dict]:
    """Search Openverse (CC0/PDM/CC-BY) and/or Wikimedia Commons without any API key."""
    q = query.strip()
    if not q:
        return []
    results: list[dict] = []

    if source in ("both", "openverse"):
        try:
            r = requests.get(
                "https://api.openverse.org/v1/images/",
                params={"q": q, "license": "cc0,pdm,by", "page_size": max(1, min(limit, 12))},
                headers={"User-Agent": USER_AGENT},
                timeout=10.0,
            )
            if r.status_code == 200:
                for it in r.json().get("results", []):
                    url = it.get("url") or ""
                    if not url.startswith(("https://", "http://")):
                        continue
                    results.append({
                        "source": "openverse",
                        "id": str(it.get("id", "")),
                        "title": str(it.get("title") or q)[:80],
                        "url": url,
                        "thumb_url": it.get("thumbnail") or url,
                        "creator": str(it.get("creator") or "Unknown"),
                        "license": f"{it.get('license', '').upper()} {it.get('license_version', '')}".strip(),
                        "attribution": str(it.get("attribution") or ""),
                        "width": it.get("width"),
                        "height": it.get("height"),
                        "landing_url": it.get("foreign_landing_url") or url,
                    })
        except Exception as exc:
            logger.warning(f"Openverse search failed: {exc}")

    if source in ("both", "wikimedia"):
        try:
            r = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": f"{q} filetype:bitmap",
                    "gsrnamespace": "6",
                    "gsrlimit": str(max(1, min(limit, 10))),
                    "prop": "imageinfo",
                    "iiprop": "url|size|extmetadata",
                    "iiurlwidth": "640",
                    "format": "json",
                },
                headers={"User-Agent": USER_AGENT},
                timeout=10.0,
            )
            if r.status_code == 200:
                pages = (r.json().get("query") or {}).get("pages") or {}
                for page in pages.values():
                    info_list = page.get("imageinfo") or []
                    if not info_list:
                        continue
                    info = info_list[0]
                    meta = info.get("extmetadata") or {}
                    lic = str((meta.get("LicenseShortName") or {}).get("value") or "")
                    # Strictly allow permissive/PD/CC0/CC-BY licenses
                    lic_low = lic.lower()
                    if not any(tag in lic_low for tag in ("cc0", "public domain", "pd", "cc by")):
                        continue
                    url = info.get("url") or ""
                    if not url.startswith(("https://", "http://")):
                        continue
                    results.append({
                        "source": "wikimedia",
                        "id": str(page.get("pageid", "")),
                        "title": str(page.get("title", q)).replace("File:", "")[:80],
                        "url": url,
                        "thumb_url": info.get("thumburl") or url,
                        "creator": re.sub(r"<[^>]+>", "", str((meta.get("Artist") or {}).get("value") or "Unknown")).strip()[:80],
                        "license": lic,
                        "attribution": f"{page.get('title', '')} ({lic}) via Wikimedia Commons",
                        "width": info.get("width"),
                        "height": info.get("height"),
                        "landing_url": info.get("descriptionurl") or url,
                    })
        except Exception as exc:
            logger.warning(f"Wikimedia search failed: {exc}")

    return results[: max(limit, 12)]


def download_reference_image(item: dict) -> dict:
    """Download a selected open-license reference image into assets/references/ with attribution."""
    url = str(item.get("url", "")).strip()
    if not url.startswith(("https://", "http://")):
        raise ValueError("Invalid image URL")
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=20.0, stream=True)
    r.raise_for_status()
    ctype = (r.headers.get("content-type") or "").lower()
    if "image" not in ctype:
        raise ValueError(f"URL did not return an image (content-type: {ctype})")

    ext = Path(urlparse(url).path).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png" if "png" in ctype else (".webp" if "webp" in ctype else ".jpg")

    data = r.content
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("Image exceeds 20 MB safety limit")
    sha1 = hashlib.sha1(data).hexdigest()[:10]
    slug = _safe_slug(str(item.get("title", "ref")))
    fname = f"web_{slug}_{sha1}{ext}"
    dest = REFS_DIR / fname
    dest.write_bytes(data)

    meta = {
        "filename": fname,
        "rel_path": str(dest.relative_to(ROOT_DIR)),
        "url": f"/references/{fname}",
        "origin": "web_open_license",
        "source": item.get("source", "web"),
        "title": item.get("title", fname),
        "creator": item.get("creator", "Unknown"),
        "license": item.get("license", "Unknown"),
        "attribution": item.get("attribution", ""),
        "source_url": item.get("landing_url", url),
        "size_kb": round(len(data) / 1024, 1),
        "added_at": round(time.time(), 1),
    }
    dest.with_suffix(dest.suffix + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def list_reference_images() -> list[dict]:
    """List all uploaded and fetched reference images in assets/references/."""
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    for p in sorted(REFS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            continue
        meta_p = p.with_suffix(p.suffix + ".meta.json")
        if meta_p.is_file():
            try:
                items.append(json.loads(meta_p.read_text(encoding="utf-8")))
                continue
            except Exception:
                pass
        items.append({
            "filename": p.name,
            "rel_path": str(p.relative_to(ROOT_DIR)),
            "url": f"/references/{p.name}",
            "origin": "uploaded",
            "title": p.stem,
            "license": "User provided",
            "size_kb": round(p.stat().st_size / 1024, 1),
        })
    return items
