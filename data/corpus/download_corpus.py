"""Reproduce the curated corpus from original publisher URLs."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

DIRECTORY = Path(__file__).resolve().parent


def main():
    papers = json.loads((DIRECTORY / "manifest.json").read_text(encoding="utf-8"))
    for paper in papers:
        target = DIRECTORY / paper["filename"]
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == paper["sha256"]:
            print(f"Verified {target.name}")
            continue
        request = Request(paper["url"], headers={"User-Agent": "P05 academic corpus setup"})
        with urlopen(request, timeout=90) as response:
            content = response.read()
        if not content.startswith(b"%PDF") or hashlib.sha256(content).hexdigest() != paper["sha256"]:
            raise ValueError(f"Unexpected content or hash mismatch: {paper['url']}")
        target.write_bytes(content)
        print(f"Downloaded {target.name}")


if __name__ == "__main__":
    main()
