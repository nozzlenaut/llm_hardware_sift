from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests

from app.dataset import import_records, rebuild_readme, repository_root
from app.version import USER_AGENT

ATTACHMENT_PATTERN = re.compile(
    r"\[[^\]]+\.json\]\((https://github\.com/user-attachments/files/"
    r"[0-9]+/[A-Za-z0-9._-]+\.json)\)",
    re.IGNORECASE,
)


def attachment_urls(body: str) -> list[str]:
    urls = list(dict.fromkeys(ATTACHMENT_PATTERN.findall(body)))
    for url in urls:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc != "github.com":
            raise ValueError("Submission attachments must be hosted by GitHub")
    return urls


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Import normalized JSON attachments from a GitHub issue body"
    )
    parser.add_argument("--body-file", required=True, type=Path)
    parser.add_argument("--issue-number", required=True, type=int)
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()

    root = repository_root(args.repo_root)
    body = args.body_file.read_text(encoding="utf-8")
    urls = attachment_urls(body)
    if not urls:
        raise SystemExit("No GitHub-hosted JSON attachments were found")

    downloaded: list[Path] = []
    with tempfile.TemporaryDirectory(prefix=f"llm-sift-issue-{args.issue_number}-") as temp:
        temp_dir = Path(temp)
        session = requests.Session()
        session.headers["User-Agent"] = USER_AGENT
        for index, url in enumerate(urls, start=1):
            response = session.get(url, timeout=60)
            response.raise_for_status()
            if len(response.content) > 2_000_000:
                raise ValueError("A submitted JSON attachment exceeded the 2 MB limit")
            destination = temp_dir / f"attachment-{index}.json"
            destination.write_bytes(response.content)
            downloaded.append(destination)
        imported = import_records(downloaded, root)
        rebuild_readme(root)

    print(
        f"Issue #{args.issue_number}: imported {len(imported)} new record(s) "
        "and rebuilt README.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
