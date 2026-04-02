from __future__ import annotations

import json
import os
import subprocess
from typing import Any

from .config import AppPaths
from .models import BrowserSnapshot


class BrowserError(RuntimeError):
    pass


class AgentBrowser:
    def __init__(self, paths: AppPaths) -> None:
        self.paths = paths

    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["AGENT_BROWSER_HOME"] = str(self.paths.browser_home)
        return env

    def _run(self, *args: str, timeout: float = 20.0) -> str:
        self.paths.browser_home.mkdir(parents=True, exist_ok=True)
        self.paths.downloads_dir.mkdir(parents=True, exist_ok=True)
        self.paths.screenshots_dir.mkdir(parents=True, exist_ok=True)
        cmd = ["agent-browser", "--session", "lostandfound", *args]
        try:
            result = subprocess.run(
                cmd,
                cwd=self.paths.root,
                env=self._env(),
                text=True,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise BrowserError(f"agent-browser timed out: {' '.join(cmd)}") from exc
        if result.returncode != 0:
            raise BrowserError(result.stderr.strip() or result.stdout.strip() or "agent-browser failed")
        return result.stdout.strip()

    def open(self, url: str) -> str:
        return self._run("open", url)

    def wait(self, milliseconds: int) -> str:
        return self._run("wait", str(milliseconds))

    def snapshot(self, interactive_only: bool = True) -> BrowserSnapshot:
        args = ["snapshot"]
        if interactive_only:
            args.append("-i")
        args.append("--json")
        raw = self._run(*args)
        payload = json.loads(raw)
        if not payload.get("success"):
            raise BrowserError(payload.get("error") or "snapshot failed")
        return BrowserSnapshot.model_validate(payload["data"])

    def get_text(self, selector: str) -> str:
        return self._run("get", "text", selector)

    def get_attr(self, selector: str, name: str) -> str:
        return self._run("get", "attr", selector, name)

    def get_url(self) -> str:
        return self._run("get", "url")

    def eval(self, script: str, timeout: float = 20.0) -> str:
        self.paths.browser_home.mkdir(parents=True, exist_ok=True)
        cmd = ["agent-browser", "--session", "lostandfound", "eval", "--stdin"]
        try:
            result = subprocess.run(
                cmd,
                cwd=self.paths.root,
                env=self._env(),
                text=True,
                input=script,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise BrowserError("agent-browser eval timed out") from exc
        if result.returncode != 0:
            raise BrowserError(result.stderr.strip() or result.stdout.strip() or "agent-browser eval failed")
        return result.stdout.strip()

    def clear_network_requests(self) -> str:
        return self._run("network", "requests", "--clear")

    def network_requests(self, resource_types: str | None = None) -> list[dict[str, Any]]:
        args = ["network", "requests", "--json"]
        if resource_types:
            args.extend(["--type", resource_types])
        raw = self._run(*args, timeout=30.0)
        payload = json.loads(raw)
        if not payload.get("success"):
            raise BrowserError(payload.get("error") or "network requests failed")
        return payload.get("data", {}).get("requests", [])

    def network_request_detail(self, request_id: str) -> dict[str, Any]:
        raw = self._run("network", "request", "--json", request_id, timeout=30.0)
        payload = json.loads(raw)
        if not payload.get("success"):
            raise BrowserError(payload.get("error") or f"network request detail failed for {request_id}")
        return payload.get("data", {})

    def route_abort(self, pattern: str) -> str:
        return self._run("network", "route", pattern, "--abort")

    def clear_routes(self) -> str:
        return self._run("network", "unroute")

    def fetch_json(self, url: str, headers: dict[str, str] | None = None, timeout: float = 60.0) -> Any:
        header_json = json.dumps(headers or {})
        script = f"""
(async () => {{
  const response = await fetch({json.dumps(url)}, {{
    method: 'GET',
    credentials: 'include',
    headers: {header_json},
  }});
  const text = await response.text();
  return {{
    ok: response.ok,
    status: response.status,
    text,
  }};
}})()
"""
        raw = self.eval(script, timeout=timeout)
        payload = json.loads(raw)
        if not payload.get("ok"):
            raise BrowserError(f"fetch failed for {url}: HTTP {payload.get('status')}")
        try:
            return json.loads(payload["text"])
        except json.JSONDecodeError as exc:
            raise BrowserError(f"invalid JSON from fetch {url}") from exc

    def back(self) -> str:
        return self._run("back")

    def scroll(self, direction: str, pixels: int) -> str:
        return self._run("scroll", direction, str(pixels))

    def close_all(self) -> str:
        return self._run("close", "--all")
