"""Restore and publish the nightly snapshot, stored as the files of one GitHub release.

GitHub cannot replace a release file in one step, and its API sometimes answers 5xx, even after
doing what was asked. Publishing therefore never deletes a good file before its replacement is
safely uploaded:

1. upload every new file as `next.<name>`;
2. for each file, rename the old one to `prev.<name>` and the new one to `<name>`;
3. delete the `prev.` files.

Whatever step a run stops at, `recover` can tell from the names what happened. While a `next.`
file is left the switch is incomplete, so the `prev.` files go back. With none left, the switch
finished and the `prev.` files are only leftovers.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import httpx

from whymoved.adapters.http_policy import RetryPolicy
from whymoved.adapters.insider_store import STATE_FILE, TRADES_FILE, save_imported
from whymoved.adapters.parquet_store import CLOSE_FILE, VOLUME_FILE

logger = logging.getLogger(__name__)

API_URL = "https://api.github.com"
UPLOAD_URL = "https://uploads.github.com"
DEFAULT_TAG = "data-latest"
DEFAULT_DATA_DIR = Path("data")
NEXT = "next."
PREV = "prev."
PAGE_SIZE = 100


class ReleaseError(Exception):
    """GitHub refused a request, or kept failing through every retry."""


@dataclass(frozen=True)
class Asset:
    id: int
    name: str
    size: int
    uploaded: bool  # False for the stub that an interrupted upload leaves behind


def repair(directory: Path) -> None:
    """Make the jobs rebuild data that arrived incomplete. Changes only the local copy.

    Prices are useless with one of their two files missing, so the other goes too and the price
    job fetches the full history. Insider quarters recorded as imported would never be read
    again, so without the trades themselves the record is emptied. It is not deleted: the
    published record has to be replaced as well, even if the insider job then fails.
    """
    prices = [directory / CLOSE_FILE, directory / VOLUME_FILE]
    present = [path for path in prices if path.exists()]
    if len(present) == 1:
        logger.warning("only %s was published: fetching all prices again", present[0].name)
        present[0].unlink()
    if (directory / STATE_FILE).exists() and not (directory / TRADES_FILE).exists():
        logger.warning("%s is missing: importing every insider quarter again", TRADES_FILE)
        save_imported(directory, [])


class SnapshotRelease:
    def __init__(
        self,
        client: httpx.Client,
        repo: str,
        tag: str = DEFAULT_TAG,
        *,
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._base = f"{API_URL}/repos/{repo}/releases"
        self._uploads = f"{UPLOAD_URL}/repos/{repo}/releases"
        self._tag = tag
        self._retry = retry or RetryPolicy(max_attempts=6, base_delay=2.0)
        self._sleep = sleep

    def restore(self, directory: Path) -> bool:
        """Download the snapshot into `directory`. False only if nothing was ever published."""
        release = self._find()
        if release is None:
            return False
        self.recover(release)
        directory.mkdir(parents=True, exist_ok=True)
        for asset in self._assets(release).values():
            if not asset.uploaded:
                logger.warning("skipping %s: its upload never finished", asset.name)
                continue
            content = self._request(
                "GET",
                f"{self._base}/assets/{asset.id}",
                headers={"accept": "application/octet-stream"},
            ).content
            if len(content) != asset.size:
                raise ReleaseError(f"{asset.name}: got {len(content)} of {asset.size} bytes")
            (directory / asset.name).write_bytes(content)
            logger.info("restored %s (%d bytes)", asset.name, asset.size)
        return True

    def publish(self, directory: Path) -> None:
        """Replace the published files with those in `directory`; other files stay as they are."""
        paths = sorted(p for p in directory.iterdir() if p.is_file() and p.name[0] != ".")
        if not paths:
            raise ReleaseError(f"nothing to publish in {directory}")
        release = self._find()
        if release is None:
            release = self._create()
        self.recover(release)

        staged = {path.name: self._upload(release, path) for path in paths}
        current = self._assets(release)
        for name, new_id in staged.items():
            old = current.get(name)
            if old is not None and not old.uploaded:
                self._delete(old.id)  # a stub holds no data worth keeping
            elif old is not None:
                self._rename(old.id, PREV + name)
            self._rename(new_id, name)
        logger.info("published %d files", len(staged))
        self.recover(release)

    def recover(self, release: int) -> None:
        """Undo a switch that stopped halfway, and delete what earlier runs left behind."""
        assets = self._assets(release)
        staged = [a for a in assets.values() if a.name.startswith(NEXT)]
        previous = [a for a in assets.values() if a.name.startswith(PREV)]
        for asset in previous:
            if not staged:
                self._delete(asset.id)
                continue
            name = asset.name.removeprefix(PREV)
            logger.warning("the last publish stopped halfway: putting back %s", name)
            if name in assets:
                self._delete(assets[name].id)
            self._rename(asset.id, name)
        # Last, because their presence is what marks the switch as incomplete.
        for asset in staged:
            self._delete(asset.id)

    def _find(self) -> int | None:
        response = self._request("GET", f"{self._base}/tags/{self._tag}", missing_ok=True)
        return None if response.status_code == 404 else int(response.json()["id"])

    def _create(self) -> int:
        body = {
            "tag_name": self._tag,
            "name": "Data snapshot",
            "body": "Nightly data snapshot, replaced on every run.",
        }
        return int(self._request("POST", self._base, json=body).json()["id"])

    def _assets(self, release: int) -> dict[str, Asset]:
        found: dict[str, Asset] = {}
        page = 1
        while True:
            rows = self._request(
                "GET", f"{self._base}/{release}/assets?per_page={PAGE_SIZE}&page={page}"
            ).json()
            for row in rows:
                found[row["name"]] = Asset(
                    row["id"], row["name"], row["size"], row["state"] == "uploaded"
                )
            if len(rows) < PAGE_SIZE:
                return found
            page += 1

    def _upload(self, release: int, path: Path) -> int:
        name = NEXT + path.name
        content = path.read_bytes()

        def clear_stub() -> None:
            stub = self._assets(release).get(name)
            if stub is not None:
                self._delete(stub.id)

        row = self._request(
            "POST",
            f"{self._uploads}/{release}/assets?name={name}",
            content=content,
            headers={"content-type": "application/octet-stream"},
            before_retry=clear_stub,
        ).json()
        if row["state"] != "uploaded" or row["size"] != len(content):
            raise ReleaseError(f"{path.name} did not upload completely")
        logger.info("uploaded %s (%d bytes)", path.name, len(content))
        return int(row["id"])

    def _rename(self, asset: int, name: str) -> None:
        self._request("PATCH", f"{self._base}/assets/{asset}", json={"name": name})

    def _delete(self, asset: int) -> None:
        # Missing is fine: GitHub can answer 500 to a delete that did happen.
        self._request("DELETE", f"{self._base}/assets/{asset}", missing_ok=True)

    def _request(
        self,
        method: str,
        url: str,
        *,
        json: object = None,
        content: bytes | None = None,
        headers: dict[str, str] | None = None,
        missing_ok: bool = False,
        before_retry: Callable[[], None] | None = None,
    ) -> httpx.Response:
        for attempt in range(1, self._retry.max_attempts + 1):
            if attempt > 1 and before_retry is not None:
                before_retry()
            try:
                response = self._client.request(
                    method, url, json=json, content=content, headers=headers
                )
            except httpx.TransportError as exc:
                problem = f"network error: {exc}"
            else:
                status = response.status_code
                if response.is_success or (status == 404 and missing_ok):
                    return response
                problem = f"HTTP {status}: {response.text[:200]}"
                if status < 500 and status != 429:
                    raise ReleaseError(f"{method} {url}: {problem}")
            if attempt < self._retry.max_attempts:
                delay = self._retry.backoff(attempt)
                logger.warning("%s %s: %s; retrying in %.0fs", method, url, problem, delay)
                self._sleep(delay)
        raise ReleaseError(f"{method} {url} failed {self._retry.max_attempts} times: {problem}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore or publish the nightly snapshot.")
    parser.add_argument("action", choices=["restore", "publish"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Request URLs of redirected downloads carry temporary signatures.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    repo, token = os.environ.get("GITHUB_REPOSITORY"), os.environ.get("GH_TOKEN")
    if not repo or not token:
        logger.error("GITHUB_REPOSITORY and GH_TOKEN must be set")
        return 2
    headers = {"authorization": f"Bearer {token}", "accept": "application/vnd.github+json"}
    try:
        with httpx.Client(headers=headers, timeout=120.0, follow_redirects=True) as client:
            release = SnapshotRelease(client, repo)
            if args.action == "publish":
                release.publish(args.data_dir)
            elif release.restore(args.data_dir):
                repair(args.data_dir)
            else:
                logger.info("no previous snapshot yet")
    except (ReleaseError, OSError) as exc:
        logger.error("snapshot %s failed: %s", args.action, exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
