"""Client for the GitHub repository search endpoint.

It follows docs/ETHICS.md, section 4: one request at a time, at most 25 searches per minute, a
timeout on every request, a bounded number of attempts, and a full stop on HTTP 403 or 429.
"""

from __future__ import annotations

import os
import shutil
import subprocess  # nosec B404
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

import requests

from src import config

BLOCKED_STATUSES = frozenset({403, 429})
TRANSIENT_ERRORS = (
    requests.Timeout,
    requests.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)


class GitHubClientError(RuntimeError):
    """The request failed, and sending it again would not help."""


class AccessBlocked(GitHubClientError):
    """GitHub answered 403 or 429. Nothing may be sent before ``resume_after``."""

    def __init__(self, status: int, resume_after: datetime) -> None:
        super().__init__(
            f"GitHub answered HTTP {status}. Do not resume before {resume_after.isoformat()}."
        )
        self.status = status
        self.resume_after = resume_after


class Clock(Protocol):
    def now(self) -> datetime: ...

    def monotonic(self) -> float: ...

    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    """Real time. Tests replace this class, so they never wait."""

    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


@dataclass(frozen=True)
class SearchPage:
    """One page of results. ``items`` contain personal data and must not be written to disk."""

    total_count: int
    incomplete_results: bool
    has_next: bool
    items: tuple[Mapping[str, Any], ...]
    received_at: datetime


@dataclass(frozen=True)
class RequestLogEntry:
    """One HTTP attempt, successful or not."""

    sent_at: str
    query: str
    page: int
    attempt: int
    outcome: str = ""
    http_status: int | None = None
    total_count: int | None = None
    incomplete_results: bool | None = None
    items_returned: int | None = None
    rate_limit_remaining: int | None = None


@dataclass(frozen=True)
class _Attempt:
    outcome: str
    page: SearchPage | None = None
    retry_after_s: int = 0


class GitHubSearchClient:
    """Sends one search at a time and reports every attempt to ``log_request``."""

    def __init__(
        self,
        token: str,
        log_request: Callable[[RequestLogEntry], None],
        session: requests.Session | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._session = session or requests.Session()
        self._session.headers.update(
            {
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {token}",
                "User-Agent": config.USER_AGENT,
                "X-GitHub-Api-Version": config.API_VERSION,
            }
        )
        self._log_request = log_request
        self._clock = clock or SystemClock()
        self._next_request_at = self._clock.monotonic()

    def search(self, query: str, page: int) -> SearchPage:
        """Return one page. Network errors, server errors and incomplete results are retried."""
        result = _Attempt("not sent")
        for attempt in range(1, config.MAX_ATTEMPTS + 1):
            result = self._attempt(query, page, attempt)
            if result.page is not None and not result.page.incomplete_results:
                return result.page
            if attempt < config.MAX_ATTEMPTS:
                pause = config.BACKOFF_BASE_S * 2 ** (attempt - 1)
                self._clock.sleep(max(pause, result.retry_after_s))
        if result.page is not None:
            return result.page  # still incomplete: the caller sees the flag and the log records it
        raise GitHubClientError(
            f"No usable response after {config.MAX_ATTEMPTS} attempts ({result.outcome})."
        )

    def _attempt(self, query: str, page: int, attempt: int) -> _Attempt:
        self._wait_for_turn()
        entry = RequestLogEntry(_timestamp(self._clock.now()), query, page, attempt)
        params = {"q": query, "per_page": config.RESULTS_PER_PAGE, "page": page}
        try:
            response = self._session.get(config.SEARCH_URL, params=params, timeout=config.TIMEOUT_S)
        except TRANSIENT_ERRORS as error:
            outcome = type(error).__name__
            self._log_request(replace(entry, outcome=outcome))
            return _Attempt(outcome)

        self._hold_if_quota_is_spent(response.headers)
        entry = replace(
            entry,
            http_status=response.status_code,
            rate_limit_remaining=_to_int(response.headers.get("x-ratelimit-remaining")),
        )
        return self._interpret(response, entry)

    def _interpret(self, response: requests.Response, entry: RequestLogEntry) -> _Attempt:
        """Decide whether a response is usable, worth another attempt, or a reason to stop."""
        status = response.status_code
        if status in BLOCKED_STATUSES:
            blocked = AccessBlocked(status, _earliest_resume(response.headers, self._clock.now()))
            try:
                self._log_request(replace(entry, outcome="blocked"))
            except OSError as error:  # the resume time matters more than a log row
                raise blocked from error
            raise blocked
        if status >= 500:
            self._log_request(replace(entry, outcome="server_error"))
            retry_after_s = _to_int(response.headers.get("retry-after")) or 0
            return _Attempt(f"HTTP {status}", retry_after_s=retry_after_s)
        if status != 200:
            self._log_request(replace(entry, outcome="rejected"))
            raise GitHubClientError(f"GitHub rejected the request with HTTP {status}.")

        try:
            body = response.json()
        except requests.exceptions.JSONDecodeError:
            self._log_request(replace(entry, outcome="invalid_json"))
            return _Attempt("invalid JSON")

        page = _to_page(body, "next" in response.links, self._clock.now())
        outcome = "incomplete" if page.incomplete_results else "ok"
        self._log_request(
            replace(
                entry,
                outcome=outcome,
                total_count=page.total_count,
                incomplete_results=page.incomplete_results,
                items_returned=len(page.items),
            )
        )
        return _Attempt(outcome, page)

    def _wait_for_turn(self) -> None:
        wait_s = self._next_request_at - self._clock.monotonic()
        if wait_s > 0:
            self._clock.sleep(wait_s)
        self._next_request_at = self._clock.monotonic() + config.MIN_INTERVAL_S

    def _hold_if_quota_is_spent(self, headers: Mapping[str, str]) -> None:
        """When no requests remain, wait for the reset instead of provoking a 403."""
        reset = _to_int(headers.get("x-ratelimit-reset"))
        if reset is None or _to_int(headers.get("x-ratelimit-remaining")) != 0:
            return
        wait_s = reset - self._clock.now().timestamp() + 1
        self._next_request_at = max(self._next_request_at, self._clock.monotonic() + wait_s)


def read_token() -> str:
    """Read the token from GITHUB_TOKEN or the GitHub CLI. It is never logged or stored."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return _checked(token)
    gh_path = shutil.which("gh")
    if gh_path is None:
        raise GitHubClientError("Set GITHUB_TOKEN, or install the GitHub CLI and log in.")
    # Fixed arguments, no shell and no user input.
    result = subprocess.run(  # nosec B603
        [gh_path, "auth", "token"], capture_output=True, text=True, check=False, timeout=30
    )
    token = result.stdout.strip()
    if result.returncode != 0 or not token:
        raise GitHubClientError("The GitHub CLI returned no token. Run `gh auth login` first.")
    return _checked(token)


def _checked(token: str) -> str:
    """Reject a malformed token here, because ``requests`` would quote it in its own error."""
    if len(token.split()) != 1:
        raise GitHubClientError("The GitHub token contains spaces or line breaks.")
    return token


def _to_page(body: Any, has_next: bool, received_at: datetime) -> SearchPage:
    is_valid = (
        isinstance(body, dict)
        and isinstance(body.get("total_count"), int)
        and isinstance(body.get("incomplete_results"), bool)
        and isinstance(body.get("items"), list)
    )
    if not is_valid:
        raise GitHubClientError("The response does not have the documented structure.")
    return SearchPage(
        total_count=body["total_count"],
        incomplete_results=body["incomplete_results"],
        has_next=has_next,
        items=tuple(body["items"]),
        received_at=received_at,
    )


def _earliest_resume(headers: Mapping[str, str], now: datetime) -> datetime:
    """Latest of: one minute, ``retry-after``, and the reset time if the quota is spent."""
    candidates = [now + timedelta(seconds=config.MIN_COOLDOWN_S)]
    retry_after_s = _to_int(headers.get("retry-after"))
    if retry_after_s is not None:
        candidates.append(now + timedelta(seconds=retry_after_s))
    reset = _to_int(headers.get("x-ratelimit-reset"))
    if reset is not None and _to_int(headers.get("x-ratelimit-remaining")) == 0:
        candidates.append(datetime.fromtimestamp(reset, tz=UTC))
    return max(candidates)


def _timestamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def _to_int(value: str | None) -> int | None:
    return int(value) if value is not None and value.isdigit() else None
