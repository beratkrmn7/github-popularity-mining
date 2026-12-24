"""Shared test doubles. No test touches the network or waits in real time."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

START = datetime(2026, 12, 24, 12, 0, tzinfo=UTC)


class FakeClock:
    """A clock that moves only when the code under test sleeps."""

    def __init__(self) -> None:
        self.elapsed = 0.0
        self.sleeps: list[float] = []

    def now(self) -> datetime:
        return START + timedelta(seconds=self.elapsed)

    def monotonic(self) -> float:
        return self.elapsed

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.elapsed += seconds


class FakeResponse:
    """The parts of ``requests.Response`` that the client reads."""

    def __init__(
        self,
        status: int = 200,
        body: Any = None,
        headers: dict[str, str] | None = None,
        has_next: bool = False,
    ) -> None:
        self.status_code = status
        self.headers = headers or {}
        self.links = {"next": {"url": "https://api.github.com/next"}} if has_next else {}
        self._body = body

    def json(self) -> Any:
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


class FakeSession:
    """Replays a script of responses and errors, and records every request."""

    def __init__(self, script: Iterable[FakeResponse | Exception]) -> None:
        self.headers: dict[str, str] = {}
        self.calls: list[dict[str, Any]] = []
        self._script = list(script)

    def get(self, url: str, params: dict[str, Any], timeout: Any) -> FakeResponse:
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        step = self._script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def search_body(
    items: list[dict[str, Any]], total: int | None = None, incomplete: bool = False
) -> dict[str, Any]:
    return {
        "total_count": len(items) if total is None else total,
        "incomplete_results": incomplete,
        "items": items,
    }


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def make_item() -> Callable[..., dict[str, Any]]:
    """Build an API item that includes the personal fields a real response has."""

    def build(repo_id: int = 1, **overrides: Any) -> dict[str, Any]:
        item = {
            "id": repo_id,
            "name": "SECRET-repo-name",
            "full_name": "SECRET-owner/SECRET-repo-name",
            "html_url": "https://github.com/SECRET-owner/SECRET-repo-name",
            "owner": {"login": "SECRET-owner", "id": 987654, "type": "User"},
            "private": False,
            "fork": False,
            "description": "SECRET description",
            "homepage": "https://SECRET.example",
            "created_at": "2020-10-06T08:30:00Z",
            "pushed_at": "2021-01-01T00:00:00Z",
            "size": 120,
            "language": "Python",
            "license": {"key": "mit", "spdx_id": "MIT"},
            "topics": ["SECRET-topic", "other"],
            "has_wiki": True,
            "archived": False,
            "stargazers_count": 25,
            "forks_count": 3,
            "open_issues_count": 2,
        }
        return {**item, **overrides}

    return build
