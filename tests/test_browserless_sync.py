from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import typer

from lostandfound.config import AppPaths
from lostandfound.models import Author, BookmarkRecord, Engagement
from lostandfound.x_bookmarks import XBookmarkScraper
from lostandfound.x_client import (
    BrowserProfileCandidate,
    XSessionAuth,
    XSessionError,
    discover_browser_profiles,
    extract_chrome_x_session,
)
from lostandfound.x_session import resolve_http_session


def make_paths(root: Path) -> AppPaths:
    data_dir = root / "data"
    return AppPaths(
        root=root,
        data_dir=data_dir,
        artifacts_dir=root / "artifacts",
        downloads_dir=root / "artifacts" / "downloads",
        models_dir=root / "models",
        screenshots_dir=root / "screenshots",
        db_path=data_dir / "lostandfound.sqlite3",
        x_session_pref_path=data_dir / "x-session.json",
    )


def make_record() -> BookmarkRecord:
    return BookmarkRecord(
        bookmark_id="1",
        tweet_id="1",
        tweet_url="https://x.com/example/status/1",
        published_at="1:00 PM · Apr 1, 2026",
        author=Author(display_name="Example", handle="@example", is_verified=False),
        tweet_text="hello",
        tweet_full_text_expanded="hello",
        engagement=Engagement(likes=1, views=5),
        scraped_at="2026-04-06T00:00:00+00:00",
        missing_fields=[],
        extraction_warnings=[],
    )


class BrowserlessSyncTests(unittest.TestCase):
    def test_records_equal_ignores_scraped_at_and_engagement(self) -> None:
        scraper = XBookmarkScraper(client=object())  # type: ignore[arg-type]
        left = make_record()
        right = make_record()
        right.scraped_at = "2026-04-06T01:00:00+00:00"
        right.engagement = Engagement(likes=999, views=12345)

        self.assertTrue(scraper._records_equal(left, right))

    def test_records_equal_detects_meaningful_content_change(self) -> None:
        scraper = XBookmarkScraper(client=object())  # type: ignore[arg-type]
        left = make_record()
        right = make_record()
        right.tweet_text = "changed"
        right.tweet_full_text_expanded = "changed"

        self.assertFalse(scraper._records_equal(left, right))

    def test_extract_chrome_x_session_supports_saved_custom_user_data_dir(self) -> None:
        sentinel = XSessionAuth(
            csrf_token="ct0",
            cookie_header="ct0=ct0; auth_token=auth",
            chrome_user_data_dir=Path("/tmp/custom-browser"),
            profile_directory="Default",
            browser_name="custom",
            safe_storage_service="Arc Safe Storage",
            safe_storage_account="Arc",
        )
        with mock.patch("lostandfound.x_client._extract_from_user_data_dir", return_value=sentinel) as extract_mock:
            session = extract_chrome_x_session(
                chrome_user_data_dir="/tmp/custom-browser",
                profile_directory="Default",
                browser_name="custom",
                safe_storage_service="Arc Safe Storage",
                safe_storage_account="Arc",
            )

        self.assertIs(session, sentinel)
        kwargs = extract_mock.call_args.kwargs
        self.assertEqual(kwargs["browser_label"], "custom")
        self.assertEqual(kwargs["safe_storage_candidates"][0], ("Arc Safe Storage", "Arc"))

    def test_explicit_browser_with_multiple_logged_in_profiles_requires_profile_or_tty_choice(self) -> None:
        candidates = [
            BrowserProfileCandidate(
                browser_name="arc",
                user_data_dir=Path("/tmp/arc"),
                profile_directory="Default",
                safe_storage_candidates=(("Arc Safe Storage", "Arc"),),
            ),
            BrowserProfileCandidate(
                browser_name="arc",
                user_data_dir=Path("/tmp/arc"),
                profile_directory="Profile 1",
                safe_storage_candidates=(("Arc Safe Storage", "Arc"),),
            ),
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = make_paths(Path(temp_dir))
            with (
                mock.patch("lostandfound.x_session.discover_browser_profiles", return_value=candidates),
                mock.patch("lostandfound.x_session.browser_profile_has_x_cookie_rows", return_value=True),
                mock.patch.object(sys.stdin, "isatty", return_value=False),
                mock.patch.object(sys.stdout, "isatty", return_value=False),
            ):
                with self.assertRaises(typer.BadParameter):
                    resolve_http_session(paths=paths, browser_name="arc")

    def test_saved_session_rewrite_persists_safe_storage_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = make_paths(root)
            paths.data_dir.mkdir(parents=True, exist_ok=True)
            paths.x_session_pref_path.write_text(
                json.dumps(
                    {
                        "browser_name": "arc",
                        "chrome_user_data_dir": "/tmp/arc",
                        "chrome_profile_directory": "Default",
                    }
                ),
                encoding="utf-8",
            )
            session = XSessionAuth(
                csrf_token="ct0",
                cookie_header="ct0=ct0; auth_token=auth",
                chrome_user_data_dir=Path("/tmp/arc"),
                profile_directory="Default",
                browser_name="arc",
                safe_storage_service="Arc Safe Storage",
                safe_storage_account="Arc",
            )

            with mock.patch("lostandfound.x_session.extract_chrome_x_session", return_value=session):
                resolved = resolve_http_session(paths=paths)

            self.assertEqual(resolved.safe_storage_service, "Arc Safe Storage")
            saved = json.loads(paths.x_session_pref_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["safe_storage_service"], "Arc Safe Storage")
            self.assertEqual(saved["safe_storage_account"], "Arc")

    def test_saved_session_failure_does_not_fallback_to_other_accounts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            paths = make_paths(root)
            paths.data_dir.mkdir(parents=True, exist_ok=True)
            paths.x_session_pref_path.write_text(
                json.dumps(
                    {
                        "browser_name": "arc",
                        "chrome_user_data_dir": "/tmp/arc",
                        "chrome_profile_directory": "Default",
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch(
                    "lostandfound.x_session.extract_chrome_x_session",
                    side_effect=XSessionError("expired session"),
                ),
                mock.patch("lostandfound.x_session.discover_browser_profiles") as discover_mock,
            ):
                with self.assertRaises(typer.BadParameter) as context:
                    resolve_http_session(paths=paths)

            self.assertIn("saved X session selection is no longer usable", str(context.exception))
            discover_mock.assert_not_called()

    def test_discover_browser_profiles_supports_custom_browser_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_data_dir = Path(temp_dir)
            profile_dir = user_data_dir / "Default"
            profile_dir.mkdir(parents=True, exist_ok=True)
            (profile_dir / "Cookies").write_bytes(b"")

            candidates = discover_browser_profiles(
                chrome_user_data_dir=user_data_dir,
                browser_name="custom",
            )

        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].browser_name, "custom")


if __name__ == "__main__":
    unittest.main()
