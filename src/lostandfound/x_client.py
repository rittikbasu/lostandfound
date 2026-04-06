from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import json
import plistlib
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


X_PUBLIC_BEARER = (
    "AAAAAAAAAAAAAAAAAAAAANRILgAAAAAAnNwIzUejRCOuH5E6I8xnZz4puTs%3D1Zv7ttfk8LF81IUq16cHjhLTvJu4FA33AGWWjCpTnA"
)
BOOKMARKS_QUERY_ID = "Z9GWmP0kP2dajyckAaDUBw"
BOOKMARKS_OPERATION = "Bookmarks"
BOOKMARKS_GRAPHQL_FEATURES = {
    "graphql_timeline_v2_bookmark_timeline": True,
    "rweb_tipjar_consumption_enabled": True,
    "responsive_web_graphql_exclude_directive_enabled": True,
    "verified_phone_label_enabled": False,
    "creator_subscriptions_tweet_preview_api_enabled": True,
    "creator_subscriptions_quote_tweet_preview_enabled": False,
    "responsive_web_graphql_timeline_navigation_enabled": True,
    "responsive_web_graphql_skip_user_profile_image_extensions_enabled": False,
    "communities_web_enable_tweet_community_results_fetch": True,
    "c9s_tweet_anatomy_moderator_badge_enabled": True,
    "articles_preview_enabled": True,
    "responsive_web_edit_tweet_api_enabled": True,
    "graphql_is_translatable_rweb_tweet_is_translatable_enabled": True,
    "view_counts_everywhere_api_enabled": True,
    "longform_notetweets_consumption_enabled": True,
    "responsive_web_twitter_article_tweet_consumption_enabled": True,
    "tweet_awards_web_tipping_enabled": False,
    "tweetypie_unmention_optimization_enabled": True,
    "responsive_web_uc_gql_enabled": True,
    "vibe_api_enabled": True,
    "responsive_web_text_conversations_enabled": False,
    "freedom_of_speech_not_reach_fetch_enabled": True,
    "standardized_nudges_misinfo": True,
    "longform_notetweets_rich_text_read_enabled": True,
    "longform_notetweets_inline_media_enabled": True,
    "rweb_video_timestamps_enabled": True,
    "responsive_web_enhance_cards_enabled": False,
    "tweet_with_visibility_results_prefer_gql_limited_actions_policy_enabled": True,
    "responsive_web_media_download_video_enabled": False,
}
BOOKMARKS_GRAPHQL_FIELD_TOGGLES = {
    "withArticleRichContentState": True,
    "withArticlePlainText": True,
    "withArticleSummaryText": True,
    "withArticleVoiceOver": True,
}
MACOS_COOKIE_IV_HEX = "20" * 16
OPENSSL_BINARY = shutil.which("openssl") or "openssl"
CHROME_SAFE_STORAGE_CANDIDATES = (
    ("Chrome Safe Storage", "Chrome"),
    ("Chrome Safe Storage", "Google Chrome"),
    ("Google Chrome Safe Storage", "Chrome"),
    ("Google Chrome Safe Storage", "Google Chrome"),
    ("Chromium Safe Storage", "Chromium"),
    ("Brave Safe Storage", "Brave"),
    ("Brave Browser Safe Storage", "Brave Browser"),
)


@lru_cache(maxsize=1)
def browser_definitions() -> tuple[BrowserDefinition, ...]:
    home = Path.home()
    return (
        BrowserDefinition(
            name="arc",
            bundle_ids=("company.thebrowser.browser",),
            user_data_dir=home / "Library" / "Application Support" / "Arc" / "User Data",
            safe_storage_candidates=(
                ("Arc Safe Storage", "Arc"),
                ("Arc Safe Storage", "The Browser Company"),
                ("The Browser Company Safe Storage", "Arc"),
                ("The Browser Company Safe Storage", "The Browser Company"),
                ("Chromium Safe Storage", "Chromium"),
            ),
        ),
        BrowserDefinition(
            name="chromium",
            bundle_ids=("org.chromium.Chromium",),
            user_data_dir=home / "Library" / "Application Support" / "Chromium",
            safe_storage_candidates=(("Chromium Safe Storage", "Chromium"),),
        ),
        BrowserDefinition(
            name="chrome",
            bundle_ids=("com.google.Chrome",),
            user_data_dir=home / "Library" / "Application Support" / "Google" / "Chrome",
            safe_storage_candidates=(
                ("Chrome Safe Storage", "Chrome"),
                ("Chrome Safe Storage", "Google Chrome"),
                ("Google Chrome Safe Storage", "Chrome"),
                ("Google Chrome Safe Storage", "Google Chrome"),
            ),
        ),
        BrowserDefinition(
            name="brave",
            bundle_ids=("com.brave.Browser",),
            user_data_dir=home / "Library" / "Application Support" / "BraveSoftware" / "Brave-Browser",
            safe_storage_candidates=(
                ("Brave Safe Storage", "Brave"),
                ("Brave Browser Safe Storage", "Brave Browser"),
                ("Chromium Safe Storage", "Chromium"),
            ),
        ),
    )


class XSessionError(RuntimeError):
    pass


@dataclass(frozen=True)
class XSessionAuth:
    csrf_token: str
    cookie_header: str
    chrome_user_data_dir: Path
    profile_directory: str
    browser_name: str
    safe_storage_service: str | None = None
    safe_storage_account: str | None = None


@dataclass(frozen=True)
class BrowserDefinition:
    name: str
    bundle_ids: tuple[str, ...]
    user_data_dir: Path
    safe_storage_candidates: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class BrowserProfileCandidate:
    browser_name: str
    user_data_dir: Path
    profile_directory: str
    safe_storage_candidates: tuple[tuple[str, str], ...]


def _browser_by_name(name: str | None) -> BrowserDefinition | None:
    if not name:
        return None
    normalized = name.strip().lower()
    if normalized == "custom":
        return None
    for browser in browser_definitions():
        if browser.name == normalized:
            return browser
    raise XSessionError(f"Unsupported browser `{name}`. Use arc, chromium, chrome, or brave.")


def _combined_safe_storage_candidates() -> tuple[tuple[str, str], ...]:
    combined: list[tuple[str, str]] = list(CHROME_SAFE_STORAGE_CANDIDATES)
    for browser in browser_definitions():
        for candidate in browser.safe_storage_candidates:
            if candidate not in combined:
                combined.append(candidate)
    return tuple(combined)


def _macos_default_browser_bundle_id() -> str | None:
    plist_path = Path.home() / "Library" / "Preferences" / "com.apple.LaunchServices" / "com.apple.launchservices.secure.plist"
    if not plist_path.exists():
        return None
    try:
        with plist_path.open("rb") as handle:
            payload = plistlib.load(handle)
    except Exception:
        return None
    for entry in payload.get("LSHandlers", []):
        scheme = entry.get("LSHandlerURLScheme")
        bundle = entry.get("LSHandlerRoleAll")
        if scheme in {"https", "http"} and isinstance(bundle, str):
            return bundle
    return None


def autodetect_browsers() -> list[BrowserDefinition]:
    available = [browser for browser in browser_definitions() if browser.user_data_dir.exists()]
    if not available:
        return []
    by_bundle_id = {
        bundle_id: browser
        for browser in available
        for bundle_id in browser.bundle_ids
    }
    preferred_bundle = _macos_default_browser_bundle_id()
    ordered: list[BrowserDefinition] = []
    if preferred_bundle and preferred_bundle in by_bundle_id:
        ordered.append(by_bundle_id[preferred_bundle])
    for browser in available:
        if browser not in ordered:
            ordered.append(browser)
    return ordered


def _profile_sort_key(name: str) -> tuple[int, int, str]:
    if name == "Default":
        return (0, 0, name)
    if name.startswith("Profile "):
        suffix = name.removeprefix("Profile ").strip()
        if suffix.isdigit():
            return (1, int(suffix), name)
    return (2, 0, name.lower())


def _discover_profile_directories(user_data_dir: Path) -> list[str]:
    if not user_data_dir.exists():
        return []
    discovered: list[str] = []
    for child in user_data_dir.iterdir():
        if not child.is_dir():
            continue
        if child.name in {"System Profile", "Guest Profile"}:
            continue
        if (child / "Cookies").exists():
            discovered.append(child.name)
    discovered.sort(key=_profile_sort_key)
    return discovered


def discover_browser_profiles(
    *,
    chrome_user_data_dir: str | Path | None = None,
    profile_directory: str | None = None,
    browser_name: str | None = None,
) -> list[BrowserProfileCandidate]:
    candidates: list[BrowserProfileCandidate] = []
    if chrome_user_data_dir is not None:
        user_data_dir = Path(chrome_user_data_dir).expanduser()
        browser = _browser_by_name(browser_name)
        safe_storage_candidates = browser.safe_storage_candidates if browser is not None else _combined_safe_storage_candidates()
        profiles = [profile_directory] if profile_directory else _discover_profile_directories(user_data_dir)
        for profile_name in profiles:
            candidates.append(
                BrowserProfileCandidate(
                    browser_name=browser_name or "custom",
                    user_data_dir=user_data_dir,
                    profile_directory=profile_name,
                    safe_storage_candidates=safe_storage_candidates,
                )
            )
        return candidates

    browsers = [_browser_by_name(browser_name)] if browser_name else autodetect_browsers()
    for browser in browsers:
        if browser is None:
            continue
        profiles = [profile_directory] if profile_directory else _discover_profile_directories(browser.user_data_dir)
        for profile_name in profiles:
            candidates.append(
                BrowserProfileCandidate(
                    browser_name=browser.name,
                    user_data_dir=browser.user_data_dir,
                    profile_directory=profile_name,
                    safe_storage_candidates=browser.safe_storage_candidates,
                )
            )
    return candidates


def extract_x_session_from_browser_profile(candidate: BrowserProfileCandidate) -> XSessionAuth:
    return _extract_from_user_data_dir(
        user_data_dir=candidate.user_data_dir,
        profile_directory=candidate.profile_directory,
        safe_storage_candidates=candidate.safe_storage_candidates,
        browser_label=candidate.browser_name,
    )


def browser_profile_has_x_cookie_rows(candidate: BrowserProfileCandidate) -> bool:
    db_path = candidate.user_data_dir / candidate.profile_directory / "Cookies"
    if not db_path.exists():
        return False
    try:
        rows, _db_version = _query_cookie_rows(db_path, (".x.com", ".twitter.com"), ("ct0", "auth_token"))
    except (OSError, sqlite3.DatabaseError):
        return False
    available = {
        name
        for name, encrypted_value, value in rows
        if encrypted_value or value
    }
    return "ct0" in available and "auth_token" in available


def _extract_from_user_data_dir(
    *,
    user_data_dir: Path,
    profile_directory: str,
    safe_storage_candidates: tuple[tuple[str, str], ...],
    browser_label: str,
) -> XSessionAuth:
    db_path = user_data_dir / profile_directory / "Cookies"
    if not db_path.exists():
        raise XSessionError(
            f"{browser_label} cookies DB was not found at `{db_path}`. "
            "Open the browser once or pass a different `--chrome-profile-directory`."
        )

    key, selected_safe_storage = _load_macos_safe_storage_key_from_candidates(safe_storage_candidates)
    rows, db_version = _query_cookie_rows(db_path, (".x.com", ".twitter.com"), ("ct0", "auth_token"))

    decrypted: dict[str, str] = {}
    for name, encrypted_value, value in rows:
        if encrypted_value:
            decrypted[name] = _sanitize_cookie_value(name, _decrypt_chrome_cookie(encrypted_value, key, db_version))
        elif value:
            decrypted[name] = _sanitize_cookie_value(name, value)

    ct0 = decrypted.get("ct0")
    auth_token = decrypted.get("auth_token")
    if not ct0:
        raise XSessionError(
            f"No `ct0` cookie was found in {browser_label} profile `{profile_directory}` for x.com/twitter.com. "
            "Log into X in that browser, then retry."
        )
    if not auth_token:
        raise XSessionError(
            f"No `auth_token` cookie was found in {browser_label} profile `{profile_directory}` for x.com/twitter.com. "
            "Log into X in that browser, then retry."
        )

    return XSessionAuth(
        csrf_token=ct0,
        cookie_header=f"ct0={ct0}; auth_token={auth_token}",
        chrome_user_data_dir=user_data_dir,
        profile_directory=profile_directory,
        browser_name=browser_label,
        safe_storage_service=selected_safe_storage[0],
        safe_storage_account=selected_safe_storage[1],
    )


def extract_chrome_x_session(
    chrome_user_data_dir: str | Path | None = None,
    profile_directory: str = "Default",
    browser_name: str | None = None,
    safe_storage_service: str | None = None,
    safe_storage_account: str | None = None,
) -> XSessionAuth:
    if sys.platform != "darwin":
        raise XSessionError(
            "Cookie-backed X sync is currently supported on macOS only in this experiment."
        )

    if chrome_user_data_dir is not None:
        browser = _browser_by_name(browser_name)
        safe_storage_candidates = browser.safe_storage_candidates if browser is not None else _combined_safe_storage_candidates()
        if safe_storage_service and safe_storage_account:
            safe_storage_candidates = _prioritize_safe_storage_candidate(
                safe_storage_candidates,
                (safe_storage_service, safe_storage_account),
            )
        return _extract_from_user_data_dir(
            user_data_dir=Path(chrome_user_data_dir).expanduser(),
            profile_directory=profile_directory,
            safe_storage_candidates=safe_storage_candidates,
            browser_label=browser_name or "custom",
        )

    explicit_browser = _browser_by_name(browser_name) if browser_name else None
    candidates = [explicit_browser] if explicit_browser is not None else autodetect_browsers()
    if not candidates:
        raise XSessionError(
            "No supported Chromium-based browsers were detected. "
            "Install Arc, Chromium, Chrome, or Brave, or pass `--chrome-user-data-dir` explicitly."
        )

    failures: list[str] = []
    for browser in candidates:
        try:
            return _extract_from_user_data_dir(
                user_data_dir=browser.user_data_dir,
                profile_directory=profile_directory,
                safe_storage_candidates=browser.safe_storage_candidates,
                browser_label=browser.name,
            )
        except XSessionError as exc:
            failures.append(f"{browser.name}: {exc}")

    installed = ", ".join(f"{browser.name} ({browser.user_data_dir})" for browser in candidates)
    raise XSessionError(
        "Could not find a logged-in X session in the detected Chromium-based browsers. "
        f"Tried: {installed}. "
        "If X is logged into a non-default profile, pass `--chrome-profile-directory`. "
        f"Failures: {'; '.join(failures)}"
    )


class XHttpClient:
    def __init__(self, session: XSessionAuth, timeout: float = 30.0) -> None:
        self.session = session
        self.timeout = timeout
        self._graphql_headers = {
            "authorization": f"Bearer {X_PUBLIC_BEARER}",
            "x-csrf-token": self.session.csrf_token,
            "x-twitter-auth-type": "OAuth2Session",
            "x-twitter-active-user": "yes",
            "content-type": "application/json",
            "user-agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36"
            ),
            "cookie": self.session.cookie_header,
        }

    def graphql_headers(self) -> dict[str, str]:
        return dict(self._graphql_headers)

    def build_bookmarks_url(self, cursor: str | None = None) -> str:
        variables: dict[str, object] = {"count": 20}
        if cursor:
            variables["cursor"] = cursor
        params = urllib.parse.urlencode(
            {
                "variables": json.dumps(variables, separators=(",", ":")),
                "features": json.dumps(BOOKMARKS_GRAPHQL_FEATURES, separators=(",", ":")),
                "fieldToggles": json.dumps(BOOKMARKS_GRAPHQL_FIELD_TOGGLES, separators=(",", ":")),
            }
        )
        return f"https://x.com/i/api/graphql/{BOOKMARKS_QUERY_ID}/{BOOKMARKS_OPERATION}?{params}"

    def fetch_bookmarks_page(self, cursor: str | None = None) -> tuple[dict, str, dict[str, str]]:
        url = self.build_bookmarks_url(cursor)
        headers = self.graphql_headers()
        payload = self.fetch_json(url, headers=headers)
        return payload, url, headers

    def fetch_json(self, url: str, headers: dict[str, str] | None = None) -> dict:
        raw = self.fetch_text(url, headers=headers)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise XSessionError(f"X returned non-JSON content for `{url}`.") from exc

    def fetch_text(self, url: str, headers: dict[str, str] | None = None) -> str:
        last_error: XSessionError | None = None
        for attempt in range(4):
            request = urllib.request.Request(url, headers=headers or {}, method="GET")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    encoding = response.headers.get_content_charset() or "utf-8"
                    return response.read().decode(encoding, errors="replace")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")
                if exc.code in {401, 403}:
                    raise XSessionError(
                        f"X rejected the current {self.session.browser_name} session cookies. "
                        f"Open x.com in {self.session.browser_name}, confirm you are logged in, then retry."
                    ) from exc
                if exc.code == 429:
                    wait_seconds = min(15 * (2**attempt), 120)
                    last_error = XSessionError(
                        f"X rate-limited the request for `{url}` (attempt {attempt + 1}/4). "
                        f"Retrying in {wait_seconds}s."
                    )
                    if attempt < 3:
                        time.sleep(wait_seconds)
                        continue
                    raise XSessionError("X rate-limited the request repeatedly. Retry in a few minutes.") from exc
                if exc.code in {500, 502, 503, 504}:
                    wait_seconds = min(2 * (attempt + 1), 10)
                    last_error = XSessionError(
                        f"X temporarily returned HTTP {exc.code} for `{url}` (attempt {attempt + 1}/4)."
                    )
                    if attempt < 3:
                        time.sleep(wait_seconds)
                        continue
                raise XSessionError(f"X request failed with HTTP {exc.code}: {body[:300]}") from exc
            except urllib.error.URLError as exc:
                last_error = XSessionError(f"Could not reach X for `{url}`: {exc.reason}")
                if attempt < 3:
                    time.sleep(min(2 * (attempt + 1), 10))
                    continue
                raise last_error from exc
        raise last_error or XSessionError(f"X request failed for `{url}`.")

@lru_cache(maxsize=16)
def _load_macos_safe_storage_key_from_candidates(
    candidates: tuple[tuple[str, str], ...],
) -> tuple[bytes, tuple[str, str]]:
    return _load_macos_safe_storage_key_and_candidate(candidates)


@lru_cache(maxsize=16)
def _load_macos_safe_storage_key_and_candidate(
    candidates: tuple[tuple[str, str], ...],
) -> tuple[bytes, tuple[str, str]]:
    for service, account in candidates:
        password = _read_macos_generic_password(service, account)
        if password:
            return (
                hashlib.pbkdf2_hmac("sha1", password.encode("utf-8"), b"saltysalt", 1003, 16),
                (service, account),
            )
    raise XSessionError(
        "Could not read a Chromium-family Safe Storage key from macOS Keychain. "
        "Open the browser profile that is logged into X, then retry."
    )


def _prioritize_safe_storage_candidate(
    candidates: tuple[tuple[str, str], ...],
    preferred: tuple[str, str],
) -> tuple[tuple[str, str], ...]:
    ordered: list[tuple[str, str]] = []
    if preferred in candidates:
        ordered.append(preferred)
    else:
        ordered.append(preferred)
    for candidate in candidates:
        if candidate not in ordered:
            ordered.append(candidate)
    return tuple(ordered)


@lru_cache(maxsize=1)
def _macos_security_framework() -> ctypes.CDLL:
    library_path = ctypes.util.find_library("Security")
    if not library_path:
        raise XSessionError("Could not load macOS Security framework.")
    security = ctypes.CDLL(library_path)
    security.SecKeychainFindGenericPassword.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    security.SecKeychainFindGenericPassword.restype = ctypes.c_int32
    security.SecKeychainItemFreeContent.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    security.SecKeychainItemFreeContent.restype = ctypes.c_int32
    return security


def _read_macos_generic_password(service: str, account: str) -> str | None:
    try:
        return _read_macos_generic_password_native(service, account)
    except XSessionError as exc:
        if "Could not load macOS Security framework." not in str(exc):
            raise
        return _read_macos_generic_password_via_security_cli(service, account)


def _read_macos_generic_password_native(service: str, account: str) -> str | None:
    security = _macos_security_framework()
    password_length = ctypes.c_uint32()
    password_data = ctypes.c_void_p()
    status = security.SecKeychainFindGenericPassword(
        None,
        len(service),
        service.encode("utf-8"),
        len(account),
        account.encode("utf-8"),
        ctypes.byref(password_length),
        ctypes.byref(password_data),
        None,
    )
    if status == -25300:
        return None
    if status != 0:
        raise XSessionError(
            f"Could not read macOS Keychain item `{service}` / `{account}` (status {status})."
        )
    try:
        return ctypes.string_at(password_data, password_length.value).decode("utf-8")
    finally:
        security.SecKeychainItemFreeContent(None, password_data)


def _read_macos_generic_password_via_security_cli(service: str, account: str) -> str | None:
    result = subprocess.run(
        ["security", "find-generic-password", "-w", "-s", service, "-a", account],
        capture_output=True,
        text=True,
        check=False,
    )
    password = result.stdout.strip()
    return password or None


def _query_cookie_rows(
    db_path: Path,
    domains: tuple[str, ...],
    names: tuple[str, ...],
) -> tuple[list[tuple[str, bytes, str]], int]:
    with tempfile.NamedTemporaryFile(prefix="lostandfound-cookies-", suffix=".sqlite3", delete=False) as temp_file:
        temp_db = Path(temp_file.name)
    shutil.copy2(db_path, temp_db)
    try:
        with sqlite3.connect(temp_db) as conn:
            try:
                version_row = conn.execute("SELECT value FROM meta WHERE key='version'").fetchone()
            except sqlite3.DatabaseError:
                version_row = None
            db_version = int(version_row[0]) if version_row and str(version_row[0]).isdigit() else 0
            name_placeholders = ",".join("?" for _ in names)
            domain_clause = " OR ".join("host_key LIKE ?" for _ in domains)
            rows = conn.execute(
                f"""
                SELECT name, encrypted_value, value
                FROM cookies
                WHERE ({domain_clause})
                  AND name IN ({name_placeholders})
                """,
                tuple(f"%{domain}" for domain in domains) + names,
            ).fetchall()
    finally:
        temp_db.unlink(missing_ok=True)
    return [(str(name), bytes(encrypted_value or b""), str(value or "")) for name, encrypted_value, value in rows], db_version


def _decrypt_chrome_cookie(encrypted_value: bytes, key: bytes, db_version: int) -> str:
    if not encrypted_value:
        return ""
    if encrypted_value.startswith(b"v10"):
        ciphertext = encrypted_value[3:]
        result = subprocess.run(
            [
                OPENSSL_BINARY,
                "enc",
                "-aes-128-cbc",
                "-d",
                "-K",
                key.hex(),
                "-iv",
                MACOS_COOKIE_IV_HEX,
            ],
            input=ciphertext,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            raise XSessionError(
                "Failed to decrypt Chrome cookies. Close Chrome completely and retry."
            )
        plaintext = result.stdout
        if db_version >= 24 and len(plaintext) > 32:
            plaintext = plaintext[32:]
        return plaintext.decode("utf-8", errors="strict")
    return encrypted_value.decode("utf-8", errors="strict")


def _sanitize_cookie_value(name: str, value: str) -> str:
    cleaned = value.replace("\x00", "").strip()
    if not cleaned:
        raise XSessionError(f"Cookie `{name}` was empty after decryption.")
    if not all(33 <= ord(char) <= 126 for char in cleaned):
        raise XSessionError(
            f"Cookie `{name}` could not be decrypted cleanly. "
            "Close Chrome completely, confirm the right profile, and retry."
        )
    return cleaned
