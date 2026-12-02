#!/usr/bin/env python3
"""Reproducibly acquire configured public sources without overwriting raw files."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "datasets.yaml"
USER_AGENT = "Project36Phase1DatasetAcquirer/0.1 (academic data audit)"


class AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() == "a":
            self._href = dict(attrs).get("href")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.links.append((" ".join(" ".join(self._text).split()), self._href))
            self._href = None
            self._text = []


def load_config() -> dict[str, Any]:
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def request(url: str):
    return urllib.request.urlopen(
        urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=60
    )


def download_file(url: str, destination: Path) -> tuple[Path, dict[str, str]]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        print(f"KEEP existing raw file: {destination.relative_to(ROOT)}")
        return destination, {"skipped": "already_exists"}
    temporary = destination.with_name(destination.name + ".part")
    try:
        with request(url) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
            headers = {key.lower(): value for key, value in response.headers.items()}
            resolved_url = response.geturl()
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    headers["resolved_url"] = resolved_url
    print(f"DOWNLOADED {destination.relative_to(ROOT)} ({destination.stat().st_size:,} bytes)")
    return destination, headers


def download_kaggle(dataset: dict[str, Any]) -> None:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError("Install Phase 1 dependencies first: python -m pip install -r requirements.txt") from exc
    source_path = Path(
        kagglehub.dataset_download("rohitrox/healthcare-provider-fraud-detection-analysis")
    )
    destination = ROOT / dataset["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    for source in source_path.rglob("*"):
        if not source.is_file() or source.name.startswith("."):
            continue
        target = destination / source.relative_to(source_path)
        if target.exists():
            print(f"KEEP existing raw file: {target.relative_to(ROOT)}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied += 1
        print(f"COPIED {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)")
    if not copied and not any(destination.rglob("*")):
        raise RuntimeError(f"KaggleHub returned no files under {source_path}")


def fetch_cms_links(url: str, expression: str) -> list[tuple[str, str]]:
    with request(url) as response:
        html = response.read().decode("utf-8", errors="replace")
        base = response.geturl()
    parser = AnchorParser()
    parser.feed(html)
    pattern = re.compile(expression, re.IGNORECASE)
    results = []
    for label, href in parser.links:
        if pattern.search(label) or pattern.search(href):
            results.append((label, urllib.parse.urljoin(base, href)))
    return results


def acquire_configured_downloads(dataset: dict[str, Any]) -> list[Path]:
    destination = ROOT / dataset["destination"]
    result: list[Path] = []
    for spec in dataset.get("downloads", []):
        if "url" in spec:
            filename = spec.get("filename") or Path(urllib.parse.urlparse(spec["url"]).path).name
            target = destination / spec.get("path", filename)
            path, headers = download_file(spec["url"], target)
            result.append(path)
            if headers.get("x-repo-commit"):
                print(f"  Hugging Face revision: {headers['x-repo-commit']}")
        elif "link_text_regex" in spec:
            matches = fetch_cms_links(dataset["source_url"], spec["link_text_regex"])
            if not matches:
                raise RuntimeError(
                    f"No CMS download link matched {spec['link_text_regex']!r}. "
                    "Use the source page and pass the downloaded file(s) with --local-file."
                )
            for label, url in matches:
                filename = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
                if not filename:
                    raise RuntimeError(f"CMS link has no filename: {label} {url}")
                path, _ = download_file(url, destination / filename)
                print(f"  CMS link: {label}")
                result.append(path)
    expected_count = dataset.get("expected_file_count")
    if expected_count is not None and len(result) != expected_count:
        raise RuntimeError(f"Expected {expected_count} files, resolved {len(result)}")
    return result


def extract_d03_subset(archive: Path, dataset: dict[str, Any]) -> None:
    """Extract only named representative RIF tables, retaining the untouched source ZIP."""
    destination = ROOT / dataset["destination"]
    preferred = {name.casefold() for name in dataset.get("preferred_members", [])}
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            basename = Path(info.filename).name
            if info.is_dir() or basename.casefold() not in preferred:
                continue
            target = destination / basename
            if target.exists():
                print(f"KEEP extracted member: {target.relative_to(ROOT)}")
                continue
            with zipped.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            print(f"EXTRACTED selected member {basename} ({target.stat().st_size:,} bytes)")
    found = {path.name.casefold() for path in destination.iterdir() if path.is_file()}
    if not preferred.intersection(found):
        print("NOTICE: no preferred D03 claim table was found in the ZIP; inspect the archive listing.")


def download_d03(dataset: dict[str, Any], local_files: list[Path]) -> None:
    destination = ROOT / dataset["destination"]
    if local_files:
        for source in local_files:
            if not source.is_file():
                raise FileNotFoundError(source)
            target = destination / source.name
            if not target.exists():
                shutil.copy2(source, target)
                print(f"COPIED source ZIP without renaming: {target.relative_to(ROOT)}")
            if zipfile.is_zipfile(target):
                extract_d03_subset(target, dataset)
        return
    try:
        links = fetch_cms_links(dataset["source_url"], r"\.zip(?:$|\?)")
    except Exception as exc:
        raise RuntimeError(
            "CMS's collection is JavaScript-rendered and no direct ZIP could be resolved. "
            "Download the official ZIP from the configured CMS collection, then rerun with "
            "--dataset D03 --local-file /path/to/original.zip."
        ) from exc
    if not links:
        raise RuntimeError(
            "CMS exposed no static ZIP link. Download the official ZIP from the configured "
            "collection and rerun with --local-file /path/to/original.zip."
        )
    label, url = links[0]
    filename = Path(urllib.parse.unquote(urllib.parse.urlparse(url).path)).name
    archive, _ = download_file(url, destination / filename)
    print(f"  CMS collection link: {label}")
    extract_d03_subset(archive, dataset)


def copy_source_files(dataset: dict[str, Any], local_files: list[Path]) -> None:
    """Copy manually obtained files byte-for-byte, retaining source filenames."""
    destination = ROOT / dataset["destination"]
    destination.mkdir(parents=True, exist_ok=True)
    if not local_files:
        return
    for source in local_files:
        if not source.is_file():
            raise FileNotFoundError(source)
        target = destination / source.name
        if target.exists():
            print(f"KEEP existing raw file: {target.relative_to(ROOT)}")
            continue
        shutil.copy2(source, target)
        print(f"COPIED source file without renaming: {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)")


def acquire_d06(dataset: dict[str, Any]) -> None:
    raw_dir = ROOT / dataset["destination"]
    destination = raw_dir / "claimcourt-dataset"
    if (destination / "README.md").exists():
        print(f"KEEP existing supplementary repository: {destination.relative_to(ROOT)}")
        return
    raw_dir.mkdir(parents=True, exist_ok=True)
    revision = dataset.get("repository_revision") or "main"
    if revision == "main":
        try:
            request = urllib.request.Request(
                dataset["repository_api_url"],
                headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
            )
            with urllib.request.urlopen(request, timeout=30) as response:
                revision = json.load(response)["sha"]
        except Exception as exc:
            print(f"NOTICE: could not resolve GitHub commit SHA ({exc}); using branch archive.")
    archive_url = dataset["repository_archive_template"].format(revision=revision)
    archive_name = f"claimcourt-dataset-{revision[:12] if revision != 'main' else 'main'}.zip"
    archive, _ = download_file(archive_url, raw_dir / archive_name)
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for info in zipped.infolist():
            if info.is_dir():
                continue
            parts = Path(info.filename).parts
            if len(parts) < 2 or ".." in parts:
                raise RuntimeError(f"Unsafe path in GitHub archive: {info.filename}")
            relative = Path(*parts[1:])
            target = destination / relative
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(info) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
    revision_note = raw_dir / "repository_revision.json"
    revision_note.write_text(json.dumps({"repository": dataset["repository_url"], "revision": revision, "archive": archive.name}, indent=2) + "\n", encoding="utf-8")
    print(f"RESEARCH SOURCE acquired at revision {revision}; generator was not run.")


def acquire(dataset_id: str, dataset: dict[str, Any], local_files: list[Path]) -> None:
    print(f"\n== {dataset_id}: {dataset['name']} ==")
    if dataset.get("download_allowed") is False:
        print("NOT DOWNLOADED: source page links through AMA CPT license terms that do not authorize this project's use.")
        return
    if dataset_id == "D01":
        download_kaggle(dataset)
    elif dataset_id == "D03":
        download_d03(dataset, local_files)
    elif dataset_id == "D06":
        acquire_d06(dataset)
    elif dataset_id == "D02" and local_files:
        copy_source_files(dataset, local_files)
    else:
        acquire_configured_downloads(dataset)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=[f"D{i:02}" for i in range(1, 9)])
    parser.add_argument("--all", action="store_true", help="Attempt all configured sources sequentially; report each failure and continue.")
    parser.add_argument(
        "--local-file",
        action="append",
        default=[],
        type=Path,
        help="Copy a manually obtained source file unchanged (D02 CSV/dictionary or D03 source ZIP).",
    )
    parser.add_argument("--list", action="store_true", help="List configured datasets and exit.")
    args = parser.parse_args()
    datasets = load_config()["datasets"]
    if args.all and args.local_file:
        parser.error("--local-file requires --dataset so source files are copied to one known destination")
    if args.list:
        for dataset_id, dataset in datasets.items():
            print(f"{dataset_id}  {dataset['name']}  -> {dataset['destination']}")
        return 0
    if args.all:
        failures = 0
        for dataset_id, dataset in datasets.items():
            try:
                local_files = args.local_file if dataset_id in {"D02", "D03"} else []
                acquire(dataset_id, dataset, local_files)
            except Exception as exc:
                failures += 1
                print(f"ACQUISITION FAILED for {dataset_id}: {exc}", file=sys.stderr)
        return 2 if failures else 0
    if not args.dataset:
        parser.error("select one source with --dataset (or use --list)")
    try:
        acquire(args.dataset, datasets[args.dataset], args.local_file)
    except Exception as exc:
        print(f"ACQUISITION FAILED for {args.dataset}: {exc}", file=sys.stderr)
        return 2
    print("Acquisition step finished. Run: python scripts/inspect_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
