import asyncio
import json
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from swegovpub_dl import Publication, Resource

from scripts import publish_catalogue as publisher


@pytest.fixture
def collections(monkeypatch):
    rows = {
        name: Publication(
            id=f"sample:{name}",
            source="sample",
            collection=name,
            title="Skog",
            context_url="https://example.org/",
            resources=(Resource("https://example.org/a.pdf", "Fil", reported_size="1 MB"),),
            description="Skog och mark",
            creators=("Anna",),
            raw_source_metadata={"name": "År"},
        )
        for name in ("website", "webshop")
    }

    async def discover(source, collection):
        if collection not in rows:
            raise ValueError("Incomplete crawl")
        return [rows[collection]]

    monkeypatch.setattr(publisher, "SOURCES", {"sample": dict.fromkeys(rows)})
    monkeypatch.setattr(publisher, "discover", discover)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return rows


def test_roundtrip_and_metadata_only_update(tmp_path, collections, monkeypatch):
    def publish():
        return asyncio.run(publisher.publish(tmp_path, tmp_path))

    assert publish()
    full = tmp_path / "data/sample.parquet"
    minimal = tmp_path / "publications/sample.json"
    assert publisher.read_parquet(full) == list(collections.values())
    before = minimal.read_bytes()
    assert b"description" not in before
    collections["website"] = replace(collections["website"], description="Changed")
    assert publish()
    assert publisher.read_parquet(full) == list(collections.values())
    assert minimal.read_bytes() == before

    def unexpected(*args):
        pytest.fail("Unchanged data should not be rewritten")

    monkeypatch.setattr(publisher, "write_parquet", unexpected)
    monkeypatch.setattr(publisher, "write_snapshot", unexpected)
    assert publish()


def test_partial_failure_requires_baseline(tmp_path, collections, capsys):
    def publish():
        return asyncio.run(publisher.publish(tmp_path, tmp_path))

    old = collections.pop("webshop")
    assert not publish()
    assert not list(tmp_path.iterdir())
    collections["webshop"] = old
    assert publish()
    del collections["webshop"]
    collections["website"] = replace(collections["website"], title="New")
    assert not publish()
    rows = publisher.read_parquet(tmp_path / "data/sample.parquet")
    assert rows == [collections["website"], old]
    assert json.loads((tmp_path / "publications/sample.json").read_bytes()) == [
        r.to_dict(minimal=True) for r in rows
    ]
    assert "sample/webshop | retained" in capsys.readouterr().out


def test_remote_failure_then_reconcile_git(tmp_path, collections, monkeypatch):
    hub = create_autospec(publisher.HfApi, instance=True)
    monkeypatch.setattr(publisher, "HfApi", lambda: hub)
    info = SimpleNamespace(sha="revision", siblings=[])
    hub.dataset_info.return_value = info
    hub.create_commit.side_effect = RuntimeError("Upload failed")
    git = tmp_path / "git"

    def publish():
        return asyncio.run(publisher.publish(tmp_path, git, "owner/dataset"))

    with pytest.raises(RuntimeError, match="Upload failed"):
        publish()
    assert not git.exists()
    git.mkdir()
    (git / "README.md").write_text("Manual README")
    hub.create_commit.side_effect = None
    assert publish()
    args = hub.create_commit.call_args.kwargs
    assert args["parent_commit"] == "revision"
    (operation,) = args["operations"]
    assert operation.path_in_repo == "data/sample.parquet"
    assert (git / "README.md").read_text() == "Manual README"
    target = git / "publications/sample.json"
    target.write_text("stale")
    info.siblings = [SimpleNamespace(rfilename=operation.path_in_repo)]
    hub.hf_hub_download.return_value = Path(operation.path_or_fileobj)
    hub.create_commit.reset_mock()
    assert publish()
    hub.create_commit.assert_not_called()
    assert hub.hf_hub_download.call_args.kwargs["revision"] == info.sha
    assert json.loads(target.read_bytes()) == [
        r.to_dict(minimal=True) for r in collections.values()
    ]


def test_timeout_warning_requires_opt_in_and_baseline(tmp_path, collections, monkeypatch, capsys):
    def publish():
        return asyncio.run(publisher.publish(tmp_path, tmp_path))

    monkeypatch.setenv("RETAIN_ON_TIMEOUT", "sample/website")
    real = publisher.discover

    async def timeout(source, collection):
        if collection == "website":
            raise TimeoutError("All requests timed out")
        return await real(source, collection)

    monkeypatch.setattr(publisher, "discover", timeout)
    assert not publish()
    monkeypatch.setattr(publisher, "discover", real)
    assert publish()
    monkeypatch.setattr(publisher, "discover", timeout)
    assert publish()
    assert "::warning::All requests timed out" in capsys.readouterr().out
    assert publisher.read_parquet(tmp_path / "data/sample.parquet") == list(collections.values())
    monkeypatch.delenv("RETAIN_ON_TIMEOUT")
    assert not publish()
    monkeypatch.setenv("RETAIN_ON_TIMEOUT", "sample/website")
    monkeypatch.setattr(publisher, "discover", real)
    del collections["website"]
    assert not publish()


def test_reorder_only_change_updates_both_catalogues(tmp_path, collections):
    rows = list(collections.values())
    full = tmp_path / "data/sample.parquet"
    publisher.write_parquet(full, rows[::-1])
    assert asyncio.run(publisher.publish(tmp_path, tmp_path))
    assert publisher.read_parquet(full) == rows
    git = json.loads((tmp_path / "publications/sample.json").read_bytes())
    assert [r["id"] for r in git] == [r.id for r in rows]


def test_migrate_legacy_catalogue_without_content_changes(tmp_path, collections):
    rows = list(collections.values())
    full = tmp_path / "data/sample.parquet"
    publisher.write_parquet(full, rows)
    table = publisher.pq.read_table(full)
    versions = publisher.pa.array([1] * len(rows), type=publisher.pa.int32())
    publisher.pq.write_table(table.add_column(0, "schema_version", versions), full)
    assert publisher.read_parquet(full) == rows
    assert asyncio.run(publisher.publish(tmp_path, tmp_path))
    schema = publisher.pq.read_schema(full)
    assert "schema_version" not in schema.names
    assert "source" in schema.names
    assert publisher.read_parquet(full) == rows
    git = json.loads((tmp_path / "publications/sample.json").read_bytes())
    assert all("schema_version" not in r and "source" not in r for r in git)


def test_parquet_fields_match_scraper():
    assert set(publisher.SCHEMA.names) == {f.name for f in fields(Publication)}
    assert {f.name for f in publisher.RESOURCE} == {f.name for f in fields(Resource)}


def test_incremental_migration_and_empty_page_metadata(tmp_path, collections, monkeypatch):
    spider = SimpleNamespace(incremental=True, supersedes=("legacy",))
    monkeypatch.setattr(publisher, "SOURCES", {"sample": {"website": spider}})
    path = tmp_path / "data/sample.parquet"
    original = replace(collections["website"], collection="legacy")
    publisher.write_parquet(path, [original])
    calls = []

    async def discover(source, collection, *, previous, empty_pages):
        calls.append((previous, dict(empty_pages)))
        empty_pages["https://example.org/empty"] = "1:2026-01-01"
        return [collections["website"]]

    monkeypatch.setattr(publisher, "discover", discover)
    assert asyncio.run(publisher.publish(tmp_path, tmp_path))
    snapshot = path.read_bytes()
    assert asyncio.run(publisher.publish(tmp_path, tmp_path))
    assert path.read_bytes() == snapshot
    assert calls == [
        ([original], {}),
        ([collections["website"]], {"https://example.org/empty": "1:2026-01-01"}),
    ]
    assert "empty" not in (tmp_path / "publications/sample.json").read_text()

    async def failed(source, collection, *, previous, empty_pages):
        empty_pages.clear()
        raise ValueError("Incomplete snapshot")

    monkeypatch.setattr(publisher, "discover", failed)
    assert not asyncio.run(publisher.publish(tmp_path, tmp_path))
    assert path.read_bytes() == snapshot
    publisher.write_parquet(path, [original])
    assert not asyncio.run(publisher.publish(tmp_path, tmp_path))
    assert publisher.read_parquet(path) == [original]


def test_unknown_collection_does_not_migrate(collections):
    with pytest.raises(ValueError, match="Unrecognised"):
        asyncio.run(
            publisher.refresh("sample", [replace(collections["website"], collection="other")], [])
        )
