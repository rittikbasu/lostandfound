from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen


USER_AGENT = "lostandfound/0.1"


def cache_remote_image(url: str, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    extension = _guess_extension(url)
    filename = hashlib.sha256(url.encode("utf-8")).hexdigest() + extension
    destination = target_dir / filename
    if destination.exists() and destination.stat().st_size > 0:
        return destination

    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request) as response, destination.open("wb") as output:
        output.write(response.read())
    return destination


def _guess_extension(url: str) -> str:
    path = urlparse(url).path
    suffix = Path(path).suffix.lower()
    if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
        return suffix
    return ".img"
