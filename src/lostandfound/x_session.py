from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from .config import AppPaths
from .x_client import (
    BrowserProfileCandidate,
    XSessionAuth,
    XSessionError,
    browser_profile_has_x_cookie_rows,
    discover_browser_profiles,
    extract_chrome_x_session,
    extract_x_session_from_browser_profile,
)


def load_saved_x_session_preference(paths: AppPaths) -> dict[str, str] | None:
    if not paths.x_session_pref_path.exists():
        return None
    try:
        payload = json.loads(paths.x_session_pref_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    browser_name = payload.get("browser_name")
    chrome_user_data_dir = payload.get("chrome_user_data_dir")
    chrome_profile_directory = payload.get("chrome_profile_directory")
    safe_storage_service = payload.get("safe_storage_service")
    safe_storage_account = payload.get("safe_storage_account")
    if not isinstance(browser_name, str) or not isinstance(chrome_user_data_dir, str) or not isinstance(chrome_profile_directory, str):
        return None
    saved = {
        "browser_name": browser_name,
        "chrome_user_data_dir": chrome_user_data_dir,
        "chrome_profile_directory": chrome_profile_directory,
    }
    if isinstance(safe_storage_service, str) and isinstance(safe_storage_account, str):
        saved["safe_storage_service"] = safe_storage_service
        saved["safe_storage_account"] = safe_storage_account
    return saved


def save_x_session_preference(paths: AppPaths, session: XSessionAuth) -> None:
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "browser_name": session.browser_name,
        "chrome_user_data_dir": str(session.chrome_user_data_dir),
        "chrome_profile_directory": session.profile_directory,
    }
    if session.safe_storage_service and session.safe_storage_account:
        payload["safe_storage_service"] = session.safe_storage_service
        payload["safe_storage_account"] = session.safe_storage_account
    paths.x_session_pref_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def candidate_label(browser_name: str, profile_directory: str, user_data_dir: Path) -> str:
    if browser_name == "custom":
        return f"{user_data_dir} / {profile_directory}"
    return f"{browser_name} / {profile_directory}"


def choose_option_interactively(labels: list[str], prompt: str) -> int:
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        options = "\n".join(f"{index}. {label}" for index, label in enumerate(labels, start=1))
        raise typer.BadParameter(
            "Multiple logged-in X sessions were found. Rerun interactively or specify one explicitly.\n"
            f"{options}"
        )
    typer.echo("Multiple logged-in X sessions were found:")
    for index, label in enumerate(labels, start=1):
        typer.echo(f"{index}. {label}")
    selection = typer.prompt(prompt, type=int)
    if selection < 1 or selection > len(labels):
        raise typer.BadParameter("Invalid browser/profile selection.")
    return selection - 1


def resolve_candidate_selection(
    candidates: list[BrowserProfileCandidate],
    prompt: str,
) -> BrowserProfileCandidate:
    if len(candidates) == 1:
        return candidates[0]
    labels = [
        candidate_label(candidate.browser_name, candidate.profile_directory, candidate.user_data_dir)
        for candidate in candidates
    ]
    chosen_index = choose_option_interactively(labels, prompt)
    return candidates[chosen_index]


def resolve_http_session(
    *,
    paths: AppPaths,
    chrome_user_data_dir: str | None = None,
    chrome_profile_directory: str | None = None,
    browser_name: str | None = None,
) -> XSessionAuth:
    explicit_selection = (
        chrome_user_data_dir is not None
        or chrome_profile_directory is not None
        or browser_name is not None
    )
    if not explicit_selection:
        saved = load_saved_x_session_preference(paths)
        if saved is not None:
            try:
                session = extract_chrome_x_session(
                    chrome_user_data_dir=saved["chrome_user_data_dir"],
                    profile_directory=saved["chrome_profile_directory"],
                    browser_name=saved["browser_name"],
                    safe_storage_service=saved.get("safe_storage_service"),
                    safe_storage_account=saved.get("safe_storage_account"),
                )
                save_x_session_preference(paths, session)
                return session
            except XSessionError as exc:
                raise typer.BadParameter(
                    "The saved X session selection is no longer usable. "
                    "Log into X again in the saved browser/profile, or explicitly choose a different browser/profile. "
                    f"Saved selection: {candidate_label(saved['browser_name'], saved['chrome_profile_directory'], Path(saved['chrome_user_data_dir']))}. "
                    f"Reason: {exc}"
                ) from exc

    candidates = discover_browser_profiles(
        chrome_user_data_dir=chrome_user_data_dir,
        profile_directory=chrome_profile_directory,
        browser_name=browser_name,
    )
    if not candidates:
        if explicit_selection:
            raise typer.BadParameter(
                "No matching Chromium browser profiles were found. "
                "Check `--browser`, `--chrome-user-data-dir`, and `--chrome-profile-directory`."
            )
        raise typer.BadParameter(
            "No supported Chromium browser profiles were detected. "
            "Install Arc, Chromium, Chrome, or Brave and log into X."
        )

    hinted_candidates = [
        candidate
        for candidate in candidates
        if browser_profile_has_x_cookie_rows(candidate)
    ]
    if not hinted_candidates:
        detected = "\n".join(
            f"- {candidate_label(candidate.browser_name, candidate.profile_directory, candidate.user_data_dir)}"
            for candidate in candidates[:12]
        )
        raise typer.BadParameter(
            "No logged-in X session was found in the detected Chromium profiles.\n"
            f"Detected profiles:\n{detected}\n"
            "Log into X in one of them, or rerun with `--browser` and `--chrome-profile-directory`."
        )

    if explicit_selection:
        if len(hinted_candidates) > 1:
            if chrome_profile_directory is not None:
                options = "\n".join(
                    f"- {candidate_label(candidate.browser_name, candidate.profile_directory, candidate.user_data_dir)}"
                    for candidate in hinted_candidates
                )
                raise typer.BadParameter(
                    "Multiple logged-in X sessions matched the explicit selection.\n"
                    f"{options}\n"
                    "Specify a narrower `--chrome-user-data-dir` or use an interactive terminal."
                )
            matching_candidate = resolve_candidate_selection(
                hinted_candidates,
                "Select which browser/profile to use",
            )
        else:
            matching_candidate = hinted_candidates[0]
        try:
            session = extract_x_session_from_browser_profile(matching_candidate)
        except XSessionError as exc:
            raise typer.BadParameter(str(exc)) from exc
        save_x_session_preference(paths, session)
        return session

    hinted_by_browser: dict[str, list[BrowserProfileCandidate]] = {}
    browser_order: list[str] = []
    for candidate in hinted_candidates:
        if candidate.browser_name not in hinted_by_browser:
            hinted_by_browser[candidate.browser_name] = []
            browser_order.append(candidate.browser_name)
        hinted_by_browser[candidate.browser_name].append(candidate)

    failures: list[str] = []
    for candidate_browser_name in browser_order:
        browser_candidates = hinted_by_browser[candidate_browser_name]
        if len(browser_candidates) == 1:
            candidate = browser_candidates[0]
            label = candidate_label(candidate.browser_name, candidate.profile_directory, candidate.user_data_dir)
            try:
                session = extract_x_session_from_browser_profile(candidate)
            except XSessionError as exc:
                failures.append(f"{label}: {exc}")
                continue
            save_x_session_preference(paths, session)
            return session

        matching_candidate = resolve_candidate_selection(
            browser_candidates,
            "Select which browser/profile to use",
        )
        try:
            session = extract_x_session_from_browser_profile(matching_candidate)
        except XSessionError as exc:
            raise typer.BadParameter(str(exc)) from exc
        save_x_session_preference(paths, session)
        return session

    failure_detail = f"\nFailures:\n- " + "\n- ".join(failures) if failures else ""
    raise typer.BadParameter(
        "Detected X cookie rows, but could not decrypt a usable session from the preferred Chromium profiles."
        f"{failure_detail}"
    )
