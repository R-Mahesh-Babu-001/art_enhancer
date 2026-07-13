"""Batch CLI for Manga Forge.

Example:
  python ddg.py --content page.png --output ./converted --url http://127.0.0.1:7870
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def multipart(fields: dict[str, str], files: dict[str, Path]) -> tuple[bytes, str]:
    boundary = f"----MangaForge{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.extend([f"--{boundary}\r\n".encode(), f'Content-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()])
    for name, path in files.items():
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{name}"; filename="{path.name}"\r\n'.encode(),
            f"Content-Type: {content_type}\r\n\r\n".encode(), path.read_bytes(), b"\r\n",
        ])
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def request_json(url: str, data: bytes | None = None, content_type: str | None = None) -> dict:
    headers = {"Content-Type": content_type} if content_type else {}
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=1800) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser(description="Create manga style variants through the local Manga Forge API")
    parser.add_argument("--content", required=True, type=Path, help="Manga page to transform")
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--url", default="http://127.0.0.1:7870")
    args = parser.parse_args()
    if not args.content.is_file():
        parser.error(f"Content file does not exist: {args.content}")

    args.output.mkdir(parents=True, exist_ok=True)
    for index, style in enumerate([None], 1):
        fields = {}
        files = {"image": args.content}
        body, content_type = multipart(fields, files)
        try:
            job = request_json(f"{args.url.rstrip('/')}/api/jobs", body, content_type)
            print(f"[{index}/1] queued {job['id'][:8]} for the fixed house style")
            while job["status"] not in {"complete", "failed"}:
                time.sleep(2)
                job = request_json(f"{args.url.rstrip('/')}/api/jobs/{job['id']}")
                print(f"  {job['progress']:>3}% {job['message']}", end="\r")
            print()
            if job["status"] == "failed":
                print(f"  failed: {job['message']}")
                continue
            name = f"{args.content.stem}-house-style.png"
            urllib.request.urlretrieve(f"{args.url.rstrip('/')}{job['output_url']}", args.output / name)
            print(f"  saved {args.output / name}")
        except urllib.error.HTTPError as exc:
            print(f"  server error {exc.code}: {exc.read().decode(errors='replace')}")


if __name__ == "__main__":
    main()
