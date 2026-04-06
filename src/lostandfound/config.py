from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppPaths:
    root: Path
    data_dir: Path
    artifacts_dir: Path
    downloads_dir: Path
    models_dir: Path
    screenshots_dir: Path
    db_path: Path
    x_session_pref_path: Path


def discover_paths(cwd: Path | None = None) -> AppPaths:
    root = (cwd or Path.cwd()).resolve()
    data_dir = root / "data"
    artifacts_dir = root / "artifacts"
    downloads_dir = artifacts_dir / "downloads"
    models_dir = root / "models"
    screenshots_dir = root / "screenshots"
    db_path = data_dir / "lostandfound.sqlite3"
    x_session_pref_path = data_dir / "x-session.json"
    return AppPaths(
        root=root,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        downloads_dir=downloads_dir,
        models_dir=models_dir,
        screenshots_dir=screenshots_dir,
        db_path=db_path,
        x_session_pref_path=x_session_pref_path,
    )
