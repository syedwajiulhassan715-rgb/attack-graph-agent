"""Download the ATT&CK Enterprise STIX bundle and record its version in data/VERSION.

Default: if data/VERSION exists, download the exact commit it pins and check the
SHA-256, so every clone builds the same graph. `--latest` fetches the current
master file and rewrites data/VERSION.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import httpx
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BUNDLE_PATH = DATA_DIR / "enterprise-attack.json"
VERSION_PATH = DATA_DIR / "VERSION"

REPO = "mitre/cti"
FILE_PATH = "enterprise-attack/enterprise-attack.json"
RAW_URL = "https://raw.githubusercontent.com/{repo}/{ref}/{path}"
API = "https://api.github.com/repos/{repo}"
HEADERS = {"User-Agent": "kgagent-data-download", "Accept": "application/vnd.github+json"}


class DataVersion(BaseModel):
    attack_release: str
    cti_commit: str
    url: str
    sha256: str
    stix_spec_version: str
    downloaded_at: str


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(client: httpx.Client, url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes():
                f.write(chunk)
    tmp.replace(dest)


def latest_commit_and_release(client: httpx.Client) -> tuple[str, str]:
    base = API.format(repo=REPO)
    commits = client.get(f"{base}/commits", params={"path": FILE_PATH, "per_page": 1})
    commits.raise_for_status()
    commit = commits.json()[0]["sha"]
    release = client.get(f"{base}/releases/latest")
    tag = release.json().get("tag_name", "unknown") if release.is_success else "unknown"
    return commit, tag


def download_pinned(client: httpx.Client, version: DataVersion) -> None:
    if BUNDLE_PATH.exists() and sha256_of(BUNDLE_PATH) == version.sha256:
        print(f"Already present and verified: {BUNDLE_PATH.name} ({version.attack_release})")
        return
    print(f"Downloading pinned {version.attack_release} @ {version.cti_commit[:12]} ...")
    fetch(client, version.url, BUNDLE_PATH)
    actual = sha256_of(BUNDLE_PATH)
    if actual != version.sha256:
        sys.exit(f"SHA-256 mismatch: expected {version.sha256}, got {actual}")
    print("SHA-256 verified.")


def download_latest(client: httpx.Client) -> None:
    commit, tag = latest_commit_and_release(client)
    url = RAW_URL.format(repo=REPO, ref=commit, path=FILE_PATH)
    print(f"Downloading latest {tag} @ {commit[:12]} ...")
    fetch(client, url, BUNDLE_PATH)
    with BUNDLE_PATH.open(encoding="utf-8") as f:
        spec = json.load(f).get("spec_version", "unknown")
    version = DataVersion(
        attack_release=tag,
        cti_commit=commit,
        url=url,
        sha256=sha256_of(BUNDLE_PATH),
        stix_spec_version=spec,
        downloaded_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    VERSION_PATH.write_text(version.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {VERSION_PATH.relative_to(ROOT)} (sha256 {version.sha256[:16]}...)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latest", action="store_true", help="ignore the pin, fetch master")
    args = parser.parse_args()
    with httpx.Client(headers=HEADERS, timeout=120, follow_redirects=True) as client:
        if args.latest or not VERSION_PATH.exists():
            download_latest(client)
        else:
            version = DataVersion.model_validate_json(VERSION_PATH.read_text(encoding="utf-8"))
            download_pinned(client, version)


if __name__ == "__main__":
    main()
