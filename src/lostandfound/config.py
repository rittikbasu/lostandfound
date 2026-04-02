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
    browser_home: Path
    db_path: Path


def discover_paths(cwd: Path | None = None) -> AppPaths:
    root = (cwd or Path.cwd()).resolve()
    data_dir = root / "data"
    artifacts_dir = root / "artifacts"
    downloads_dir = artifacts_dir / "downloads"
    models_dir = root / "models"
    screenshots_dir = root / "screenshots"
    browser_home = root / ".agent-browser-home"
    db_path = data_dir / "lostandfound.sqlite3"
    return AppPaths(
        root=root,
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        downloads_dir=downloads_dir,
        models_dir=models_dir,
        screenshots_dir=screenshots_dir,
        browser_home=browser_home,
        db_path=db_path,
    )
