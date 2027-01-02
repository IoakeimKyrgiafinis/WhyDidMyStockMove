from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from whymoved.adapters.http_policy import RetryPolicy
from whymoved.adapters.insider_store import load_imported, save_imported
from whymoved.jobs.snapshot_release import ReleaseError, SnapshotRelease, repair

OLD = {"a.json": b"old a", "b.json": b"old b"}
NEW = {"a.json": b"new a", "b.json": b"new b", "c.json": b"new c"}


class FakeGitHub:
    """A release held in memory. Counts changes, and can fail or go down at a given one."""

    def __init__(self, files: dict[str, bytes] | None) -> None:
        self.exists = files is not None
        self.assets: dict[int, tuple[str, bytes, str]] = {}
        self.next_id = 1
        self.changes = 0
        self.down_from: int | None = None  # every change from this one on fails
        self.flaky: set[int] = set()  # these changes happen, but answer 500
        self.read_failures = 0
        for name, content in (files or {}).items():
            self.add(name, content)

    def add(self, name: str, content: bytes, state: str = "uploaded") -> int:
        self.assets[self.next_id] = (name, content, state)
        self.next_id += 1
        return self.next_id - 1

    def files(self) -> dict[str, bytes]:
        return {name: content for name, content, _ in self.assets.values()}

    def row(self, key: int) -> dict[str, object]:
        name, content, state = self.assets[key]
        return {"id": key, "name": name, "size": len(content), "state": state}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            if self.read_failures > 0:
                self.read_failures -= 1
                return httpx.Response(502)
            return self.handle(request)
        self.changes += 1
        if self.down_from is not None and self.changes >= self.down_from:
            return httpx.Response(500)
        response = self.handle(request)
        return httpx.Response(500) if self.changes in self.flaky else response

    def handle(self, request: httpx.Request) -> httpx.Response:
        path, last = request.url.path, request.url.path.rsplit("/", 1)[-1]
        if "/tags/" in path:
            return httpx.Response(200, json={"id": 7}) if self.exists else httpx.Response(404)
        if last == "releases":
            self.exists = True
            return httpx.Response(201, json={"id": 7})
        if last == "assets":
            if request.method == "GET":
                return httpx.Response(200, json=[self.row(k) for k in self.assets])
            name = request.url.params["name"]
            if name in self.files():
                return httpx.Response(422)
            return httpx.Response(201, json=self.row(self.add(name, request.content)))
        key = int(last)
        if key not in self.assets:
            return httpx.Response(404)
        if request.method == "GET":
            return httpx.Response(200, content=self.assets[key][1])
        if request.method == "DELETE":
            del self.assets[key]
            return httpx.Response(204)
        name = json.loads(request.content)["name"]
        if any(n == name and k != key for k, (n, _, _) in self.assets.items()):
            return httpx.Response(422)
        self.assets[key] = (name, *self.assets[key][1:])
        return httpx.Response(200, json=self.row(key))


def release(github: FakeGitHub) -> SnapshotRelease:
    client = httpx.Client(transport=httpx.MockTransport(github))
    return SnapshotRelease(
        client, "me/repo", retry=RetryPolicy(max_attempts=3), sleep=lambda _: None
    )


def write(directory: Path, files: dict[str, bytes]) -> Path:
    directory.mkdir(exist_ok=True)
    for name, content in files.items():
        (directory / name).write_bytes(content)
    return directory


def read(directory: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in directory.iterdir()}


def changes_in_a_publish(tmp_path: Path) -> int:
    github = FakeGitHub(OLD)
    release(github).publish(write(tmp_path / "count", NEW))
    return github.changes


def test_publish_replaces_files_and_keeps_others(tmp_path: Path) -> None:
    github = FakeGitHub({**OLD, "other.json": b"kept"})
    release(github).publish(write(tmp_path / "new", NEW))
    assert github.files() == {**NEW, "other.json": b"kept"}


def test_publish_creates_the_release(tmp_path: Path) -> None:
    github = FakeGitHub(None)
    release(github).publish(write(tmp_path / "new", NEW))
    assert github.files() == NEW


def test_publish_survives_a_500_on_any_change_that_did_happen(tmp_path: Path) -> None:
    new = write(tmp_path / "new", NEW)
    for step in range(1, changes_in_a_publish(tmp_path) + 1):
        github = FakeGitHub(OLD)
        github.flaky = {step}
        release(github).publish(new)
        assert github.files() == NEW, f"change {step}"


def test_an_outage_at_any_step_leaves_one_whole_snapshot(tmp_path: Path) -> None:
    new = write(tmp_path / "new", NEW)
    for step in range(1, changes_in_a_publish(tmp_path) + 1):
        github = FakeGitHub(OLD)
        github.down_from = step
        with pytest.raises(ReleaseError):
            release(github).publish(new)
        github.down_from = None

        target = tmp_path / f"restored{step}"
        assert release(github).restore(target)
        restored = read(target)
        assert {n: restored[n] for n in OLD} in (OLD, {n: NEW[n] for n in OLD}), f"change {step}"
        assert github.files() == restored  # nothing temporary is left

        release(github).publish(new)
        assert github.files() == NEW


def test_an_outage_during_recovery_is_recovered_too(tmp_path: Path) -> None:
    new = write(tmp_path / "new", NEW)
    for step in range(1, changes_in_a_publish(tmp_path) + 1):
        for second in range(1, 10):
            github = FakeGitHub(OLD)
            github.down_from = step
            with pytest.raises(ReleaseError):
                release(github).publish(new)
            github.down_from = github.changes + second
            try:
                release(github).restore(tmp_path / "ignored")
            except ReleaseError:
                github.down_from = None
                release(github).restore(tmp_path / "ignored")
            files = github.files()
            assert {n: files[n] for n in OLD} in (OLD, {n: NEW[n] for n in OLD})


def test_restore_retries_and_reports_a_missing_release(tmp_path: Path) -> None:
    github = FakeGitHub(OLD)
    github.read_failures = 2
    assert release(github).restore(tmp_path / "data")
    assert read(tmp_path / "data") == OLD
    assert not release(FakeGitHub(None)).restore(tmp_path / "none")


def test_restore_fails_when_github_stays_down(tmp_path: Path) -> None:
    github = FakeGitHub(OLD)
    github.read_failures = 100
    with pytest.raises(ReleaseError):
        release(github).restore(tmp_path / "data")


def test_an_unfinished_upload_is_skipped_then_replaced(tmp_path: Path) -> None:
    github = FakeGitHub(OLD)
    github.add("c.json", b"", state="starter")
    release(github).restore(tmp_path / "data")
    assert read(tmp_path / "data") == OLD
    release(github).publish(write(tmp_path / "new", NEW))
    assert github.files() == NEW


def test_publish_refuses_an_empty_folder(tmp_path: Path) -> None:
    github = FakeGitHub(OLD)
    with pytest.raises(ReleaseError):
        release(github).publish(tmp_path)
    assert github.files() == OLD


@pytest.mark.parametrize("name", ["prices_close.parquet", "prices_volume.parquet"])
def test_repair_drops_half_a_price_store(tmp_path: Path, name: str) -> None:
    write(tmp_path, {name: b"x", "news.parquet": b"n"})
    repair(tmp_path)
    assert read(tmp_path) == {"news.parquet": b"n"}


def test_repair_forgets_imported_quarters_without_their_trades(tmp_path: Path) -> None:
    save_imported(tmp_path, ["2026q3"], [1])
    repair(tmp_path)
    assert (tmp_path / "insider_quarters.json").exists()
    assert load_imported(tmp_path) == set()


def test_repair_leaves_a_complete_snapshot_alone(tmp_path: Path) -> None:
    save_imported(tmp_path, ["2026q3"], [1])
    write(
        tmp_path,
        {
            "insider_trades.parquet": b"t",
            "prices_close.parquet": b"c",
            "prices_volume.parquet": b"v",
        },
    )
    before = read(tmp_path)
    repair(tmp_path)
    assert read(tmp_path) == before
