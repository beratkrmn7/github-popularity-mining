"""The client must be slow, bounded and silent about the token, and must stop when blocked."""

from __future__ import annotations

import logging
import subprocess
from datetime import timedelta

import pytest
import requests

from src import config, github_client
from src.github_client import AccessBlocked, GitHubClientError, GitHubSearchClient, read_token
from tests.conftest import START, FakeResponse, FakeSession, search_body

pytestmark = pytest.mark.unit

TOKEN = "test-token-value"


@pytest.fixture
def build(clock):
    """Return a client with a scripted session, plus the session and the request log."""

    def _build(*script):
        session, entries = FakeSession(script), []
        return GitHubSearchClient(TOKEN, entries.append, session, clock), session, entries

    return _build


def ok(items=(), **kwargs):
    headers = kwargs.pop("headers", {"x-ratelimit-remaining": "29"})
    has_next = kwargs.pop("has_next", False)
    return FakeResponse(200, search_body(list(items), **kwargs), headers, has_next)


def test_request_uses_the_documented_endpoint_headers_and_a_timeout(build):
    client, session, _ = build(ok())
    client.search("some query", page=2)

    call = session.calls[0]
    assert call["url"] == "https://api.github.com/search/repositories"
    assert call["params"]["q"] == "some query"
    assert (call["params"]["per_page"], call["params"]["page"]) == (100, 2)
    assert call["timeout"] == config.TIMEOUT_S
    assert session.headers["Authorization"] == f"Bearer {TOKEN}"
    assert session.headers["X-GitHub-Api-Version"] == config.API_VERSION
    assert session.headers["User-Agent"] == config.USER_AGENT


def test_page_reports_totals_items_and_whether_more_pages_exist(build, make_item):
    client, _, entries = build(ok([make_item(5)], total=250, has_next=True))
    page = client.search("q", page=1)

    assert (page.total_count, page.has_next, page.incomplete_results) == (250, True, False)
    assert [item["id"] for item in page.items] == [5]
    assert (entries[0].outcome, entries[0].total_count, entries[0].items_returned) == ("ok", 250, 1)


def test_no_more_than_25_requests_start_in_any_minute(build, clock):
    client, session, _ = build(*[ok() for _ in range(26)])
    starts = []
    for _ in range(26):
        client.search("q", page=1)
        starts.append(clock.elapsed)

    assert len(session.calls) == 26
    assert starts[25] - starts[0] >= 60 - 1e-6


def test_next_request_waits_for_the_reset_when_the_quota_is_used_up(build, clock):
    reset = str(int(START.timestamp()) + 40)
    spent = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": reset}
    client, _, _ = build(ok(headers=spent), ok())
    client.search("q", page=1)
    client.search("q", page=2)

    assert clock.elapsed >= 40


@pytest.mark.parametrize(
    "failure",
    [
        requests.Timeout(),
        requests.ConnectionError(),
        FakeResponse(502),
        FakeResponse(200, requests.exceptions.JSONDecodeError("bad", "", 0)),
    ],
)
def test_transient_failures_are_retried_with_a_growing_pause(build, clock, failure):
    client, session, entries = build(failure, failure, ok())
    client.search("q", page=1)

    assert len(session.calls) == 3
    assert [entry.attempt for entry in entries] == [1, 2, 3]
    assert entries[0].outcome != "ok"
    assert [pause for pause in clock.sleeps if pause >= config.BACKOFF_BASE_S] == [5, 10]


def test_retry_after_is_respected_on_a_server_error(build, clock):
    client, _, _ = build(FakeResponse(503, headers={"retry-after": "77"}), ok())
    client.search("q", page=1)

    assert 77 in clock.sleeps


def test_retries_are_bounded(build):
    client, session, _ = build(*[requests.Timeout() for _ in range(10)])

    with pytest.raises(GitHubClientError, match="4 attempts"):
        client.search("q", page=1)
    assert len(session.calls) == config.MAX_ATTEMPTS


def test_incomplete_results_are_retried(build):
    client, session, entries = build(ok(incomplete=True), ok())

    assert client.search("q", page=1).incomplete_results is False
    assert len(session.calls) == 2
    assert entries[0].outcome == "incomplete"


def test_results_that_stay_incomplete_are_returned_with_the_flag(build):
    client, session, entries = build(*[ok(incomplete=True) for _ in range(10)])

    assert client.search("q", page=1).incomplete_results is True
    assert len(session.calls) == config.MAX_ATTEMPTS
    assert {entry.outcome for entry in entries} == {"incomplete"}


@pytest.mark.parametrize(
    ("status", "headers", "wait_s"),
    [
        (429, {"retry-after": "120"}, 120),
        (403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "RESET+300"}, 300),
        (403, {}, 60),
        (429, {"retry-after": "5"}, 60),
    ],
)
def test_403_and_429_stop_at_once_and_say_when_to_resume(build, status, headers, wait_s):
    reset = str(int(START.timestamp()) + 300)
    headers = {k: reset if v == "RESET+300" else v for k, v in headers.items()}
    client, session, entries = build(FakeResponse(status, headers=headers), ok())

    with pytest.raises(AccessBlocked) as caught:
        client.search("q", page=1)

    assert len(session.calls) == 1
    assert caught.value.status == status
    assert caught.value.resume_after >= START + timedelta(seconds=wait_s)
    assert entries[0].outcome == "blocked"


def test_a_block_is_reported_even_if_the_request_log_is_locked(clock):
    def locked_log(entry):
        raise PermissionError("the file is open in another program")

    session = FakeSession([FakeResponse(429, headers={"retry-after": "3600"})])
    client = GitHubSearchClient(TOKEN, locked_log, session, clock)

    with pytest.raises(AccessBlocked) as caught:
        client.search("q", page=1)
    assert caught.value.resume_after >= START + timedelta(seconds=3600)


@pytest.mark.parametrize("status", [401, 404, 410, 422])
def test_other_client_errors_are_not_retried(build, status):
    client, session, _ = build(FakeResponse(status), ok())

    with pytest.raises(GitHubClientError, match=str(status)):
        client.search("q", page=1)
    assert len(session.calls) == 1


@pytest.mark.parametrize(
    "body", [[], {}, {"total_count": "3", "incomplete_results": False, "items": []}]
)
def test_undocumented_response_structure_is_rejected(build, body):
    client, _, _ = build(FakeResponse(200, body))

    with pytest.raises(GitHubClientError, match="structure"):
        client.search("q", page=1)


def test_token_never_reaches_logs_errors_or_repr(build, caplog):
    client, _, entries = build(FakeResponse(401))
    with caplog.at_level(logging.DEBUG), pytest.raises(GitHubClientError) as caught:
        client.search("q", page=1)

    assert TOKEN not in caplog.text + str(caught.value) + repr(client) + repr(entries)


def test_token_comes_from_the_environment_first(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "  from-env \n")
    monkeypatch.setattr(github_client.shutil, "which", lambda _: pytest.fail("gh was called"))

    assert read_token() == "from-env"


def fake_gh(monkeypatch, returncode, stdout):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(github_client.shutil, "which", lambda _: "gh")
    result = subprocess.CompletedProcess([], returncode, stdout, "SECRET stderr")
    monkeypatch.setattr(github_client.subprocess, "run", lambda *args, **kwargs: result)


def test_token_falls_back_to_the_github_cli(monkeypatch):
    fake_gh(monkeypatch, 0, "from-gh\n")

    assert read_token() == "from-gh"


@pytest.mark.parametrize("broken", ["abc\ndef", "abc def", "abc\r\nX-Other: def"])
def test_a_token_with_inner_whitespace_is_rejected_without_showing_it(monkeypatch, broken):
    # requests would quote such a header value, and with it the token, in its own error message
    monkeypatch.setenv("GITHUB_TOKEN", broken)
    with pytest.raises(GitHubClientError) as from_environment:
        read_token()
    fake_gh(monkeypatch, 0, broken)
    with pytest.raises(GitHubClientError) as from_cli:
        read_token()

    for caught in (from_environment, from_cli):
        assert "abc" not in str(caught.value) and "def" not in str(caught.value)


def test_missing_token_gives_a_helpful_error_without_cli_output(monkeypatch):
    fake_gh(monkeypatch, 1, "")

    with pytest.raises(GitHubClientError, match="gh auth login") as caught:
        read_token()
    assert "SECRET" not in str(caught.value)


def test_missing_cli_gives_a_helpful_error(monkeypatch):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(github_client.shutil, "which", lambda _: None)

    with pytest.raises(GitHubClientError, match="GITHUB_TOKEN"):
        read_token()
