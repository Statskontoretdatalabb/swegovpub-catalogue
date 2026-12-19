"""Build both catalogues. Remote publication requires an explicit dataset ID."""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationAdd, HfApi
from swegovpub_dl import Publication, Resource, discover
from swegovpub_dl.cli import serialize, write_snapshot
from swegovpub_dl.sources import SOURCES, select_records

logger = logging.getLogger(__name__)

# All sources must have identical types even when an entire column is null.
STRING = pa.string()
RESOURCE = pa.struct([(k, STRING) for k in ("url", "label", "format", "reported_size")])
SCHEMA = pa.schema(
    [
        ("id", STRING),
        ("source", STRING),
        ("collection", STRING),
        ("title", STRING),
        ("identifier", STRING),
        ("issued", STRING),
        ("language", STRING),
        ("context_url", STRING),
        ("resources", pa.list_(RESOURCE)),
        ("creators", pa.list_(STRING)),
        ("publisher", STRING),
        ("description", STRING),
        ("subjects", pa.list_(STRING)),
        ("modified", STRING),
        ("isbn", STRING),
        ("issn", STRING),
        ("article_number", STRING),
        ("pages", pa.int32()),
        ("rights", STRING),
        ("license", STRING),
        ("raw_source_metadata", STRING),
    ]
)


EMPTY_PAGES = b"swegovpub.empty_pages"


def write_parquet(path: Path, records: list[Publication], empty_pages=None) -> None:
    rows = []
    for record in records:
        row = record.to_dict()
        # A JSON column avoids adding agency-specific fields to every Parquet schema.
        raw = record.raw_source_metadata
        row["raw_source_metadata"] = (
            json.dumps(raw, ensure_ascii=False, sort_keys=True) if raw else None
        )
        rows.append(row)
    table = pa.Table.from_pylist(rows, schema=SCHEMA)
    if empty_pages:
        table = table.replace_schema_metadata(
            {EMPTY_PAGES: json.dumps(empty_pages, sort_keys=True).encode()}
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        candidate = Path(tmp) / path.name
        pq.write_table(table, candidate, compression="zstd", compression_level=19)
        candidate.replace(path)


def read_parquet(path: Path) -> list[Publication]:
    records = []
    table = pq.read_table(path)
    if "schema_version" in table.column_names:
        if table["schema_version"].unique().to_pylist() != [1]:
            raise ValueError(f"Unknown catalogue version in {path}")
        table = table.drop_columns(["schema_version"])
    if not table.schema.equals(SCHEMA):
        raise ValueError(f"Unexpected catalogue schema in {path}")
    for row in table.to_pylist():
        row["resources"] = tuple(Resource(**r) for r in row["resources"])
        row["creators"] = tuple(row["creators"])
        row["subjects"] = tuple(row["subjects"])
        row["raw_source_metadata"] = json.loads(row["raw_source_metadata"] or "{}")
        records.append(Publication(**row))
    return records


def changes(old, new):
    before = {r.id: r for r in old}
    after = {r.id: r for r in new}
    same = sum(before[k] == after[k] for k in before.keys() & after.keys())
    return (
        len(after.keys() - before.keys()),
        len(after.keys() & before.keys()) - same,
        len(before.keys() - after.keys()),
        same,
    )


async def refresh(source, previous, summary, empty_pages=None):
    """Keep a failed collection's prior rows. Never bootstrap a partial source."""
    collections = SOURCES[source]
    empty_pages = {} if empty_pages is None else empty_pages
    migrations = {
        old: name
        for name, spider in collections.items()
        for old in getattr(spider, "supersedes", ())
    }
    if any(
        r.source != source or r.collection not in collections.keys() | migrations.keys()
        for r in previous
    ):
        raise ValueError(f"Unrecognised prior collection in {source}")
    records = []
    failed = False
    incomplete = False
    for collection, spider in collections.items():
        old = [r for r in previous if migrations.get(r.collection, r.collection) == collection]
        migrating = any(r.collection != collection for r in old)
        try:
            if getattr(spider, "incremental", False):
                empty = dict(empty_pages.get(collection, {}))
                current = await discover(source, collection, previous=old, empty_pages=empty)
                if empty:
                    empty_pages[collection] = empty
                else:
                    empty_pages.pop(collection, None)
            else:
                current = await discover(source, collection)
            # Summaries must count the rows retained after cross-listing rules.
            current = select_records(source, records, current)
        except Exception as exc:
            current = old
            key = f"{source}/{collection}"
            allowed = os.getenv("RETAIN_ON_TIMEOUT", "").split()
            if old and isinstance(exc, TimeoutError) and key in allowed:
                status = "timed out, retained"
                print(f"::warning::{exc}. Keeping {len(old)} previous records.")
            else:
                logger.exception("Discovery failed for %s", key)
                failed = True
                incomplete |= not old or migrating
                status = "retained" if old else "no baseline"
        else:
            status = "ok"
        added, updated, removed, same = changes(old, current)
        summary.append(
            f"| {source}/{collection} | {status} | {added} | {updated} | {removed} | {same} |"
        )
        records.extend(current)
    if incomplete:
        summary.append(f"| {source} | skipped incomplete first snapshot | | | | |")
        return None, True
    if len({r.id for r in records}) != len(records):
        raise ValueError(f"Overlapping IDs for {source}")
    return records, failed


def report_changes(summary: list[str]) -> None:
    report = "\n".join(summary) + "\n"
    print(report)
    if destination := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(destination).open("a", encoding="utf-8") as stream:
            stream.write(report)


async def publish(output: Path, git_dir: Path, repo: str | None = None) -> bool:
    """Read one revision, upload changed partitions, then reconcile Git snapshots."""
    summary = [
        "| Collection | Status | Added | Updated | Removed | Unchanged |",
        "|---|---|---:|---:|---:|---:|",
    ]
    failed = False
    operations = []
    snapshots = {}
    if repo:
        hub = HfApi()
        info = hub.dataset_info(repo)
        remote = {f.rfilename for f in info.siblings}

    for source in SOURCES:
        filename = f"data/{source}.parquet"
        path = output / filename
        try:
            if repo:
                prior = (
                    Path(
                        hub.hf_hub_download(repo, filename, repo_type="dataset", revision=info.sha)
                    )
                    if filename in remote
                    else None
                )
            else:
                prior = path if path.exists() else None
            previous = read_parquet(prior) if prior else []
            schema = pq.read_schema(prior) if prior else None
            metadata = (schema.metadata or {}) if prior else {}
            previous_empty = json.loads(metadata.get(EMPTY_PAGES, b"{}"))
            empty_pages = dict(previous_empty)
            records, errors = await refresh(source, previous, summary, empty_pages)
            failed |= errors
            if records is None:
                continue
            snapshot = serialize(records, pretty=True, minimal=True)
            # Upgrade a legacy partition even when its records are otherwise identical.
            if (
                records != previous
                or empty_pages != previous_empty
                or (prior and "schema_version" in schema.names)
            ):
                write_parquet(path, records, empty_pages)
                if repo:
                    operations.append(
                        CommitOperationAdd(path_in_repo=filename, path_or_fileobj=path)
                    )
            snapshots[source] = snapshot
        except Exception:
            logger.exception("Cannot stage %s", source)
            summary.append(f"| {source} | staging failed | | | | |")
            failed = True

    report_changes(summary)
    if operations:
        hub.create_commit(
            repo_id=repo,
            repo_type="dataset",
            operations=operations,
            commit_message="Refresh publication metadata",
            parent_commit=info.sha,
        )

    # Regenerate even if HF was up to date, e.g. after an interrupted Git push.
    for source, snapshot in snapshots.items():
        target = git_dir / "publications" / f"{source}.json"
        if not target.exists() or target.read_text(encoding="utf-8") != snapshot:
            write_snapshot(target, snapshot)
    return not failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("catalogue"))
    parser.add_argument("--git-dir", type=Path, help="Root directory for publications/*.json")
    parser.add_argument("--repo", help="Existing Hugging Face dataset (owner/name)")
    args = parser.parse_args()
    ok = asyncio.run(publish(args.output, args.git_dir or args.output, args.repo))
    return 0 if ok else 3  # Allow Actions to push the successful partitions first.


if __name__ == "__main__":
    raise SystemExit(main())
