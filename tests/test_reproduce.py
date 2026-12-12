"""Raw-only isolation, exact artifact comparison and the saved-audit evaluation order."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from momenta import l3_study, reproduce
from momenta.l3_report import _csv
from momenta.manifest import Manifest, sha256_file


def _raw(tmp_path):
    source = tmp_path / "source"
    path = source / "raw/sharadar/stocks.zip"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"pinned compressed source bytes")
    Manifest(source).record("sharadar/stocks", path, "https://example.invalid/stocks", "v1")
    generated = source / "raw/staged/stocks/source_year=2000/part.parquet"
    generated.parent.mkdir(parents=True)
    generated.write_bytes(b"must never be reused as an input")
    return source, path


def test_raw_reproduction_links_only_verified_downloads_and_preserves_original(tmp_path):
    source, path = _raw(tmp_path)
    original = {item: item.read_bytes() for item in source.rglob("*") if item.is_file()}
    destination = tmp_path / "rebuild"
    reproduce.stage_raw_downloads(source, destination)
    assert (destination / "raw/sharadar/stocks.zip").resolve() == path
    assert (destination / "raw/manifest.json").read_bytes() == original[
        source / "raw/manifest.json"
    ]
    assert not (destination / "raw/staged").exists()
    assert not (destination / "curated").exists()
    assert all(item.read_bytes() == value for item, value in original.items())
    with pytest.raises(ValueError, match="fresh isolated"):
        reproduce.stage_raw_downloads(source, destination)
    with pytest.raises(ValueError, match="fresh isolated"):
        reproduce.stage_raw_downloads(source, source)


def test_raw_reproduction_refuses_changed_or_escaping_pinned_inputs(tmp_path):
    source, path = _raw(tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="SHA-256"):
        reproduce.stage_raw_downloads(source, tmp_path / "changed-rebuild")
    path.unlink()
    elsewhere = tmp_path / "elsewhere.zip"
    elsewhere.write_bytes(b"pinned compressed source bytes")
    path.symlink_to(elsewhere)
    with pytest.raises(ValueError, match="escapes"):
        reproduce.stage_raw_downloads(source, tmp_path / "escaping-rebuild")


def test_saved_audit_round_trip_keeps_computed_csv_bytes_and_values(tmp_path):
    tables = tmp_path / "tables"
    tables.mkdir()
    expected = {
        "prefix_checks": (
            b"series,model,prefix,extension_excluded,excluded_prefix_exact\r\n"
            b"RAW,L1+L2,L1,True,True\r\n"
        ),
        "break_even": (
            b"series,strategy,break_even_bp,status,crossings_bp,evaluations\r\n"
            b"RAW,Static,12.5,crossing,[12.5],9\r\n"
            b"RAW,BSC,,benchmark,[],\r\n"
        ),
    }
    audit = {
        "prefix_checks": [{"series": "RAW", "model": "L1+L2", "prefix": "L1",
                           "extension_excluded": True, "excluded_prefix_exact": True}],
        "strategy_audit": {"break_even": [
            {"series": "RAW", "strategy": "Static", "break_even_bp": 12.5,
             "status": "crossing", "crossings_bp": [12.5], "evaluations": 9},
            {"series": "RAW", "strategy": "BSC", "break_even_bp": None,
             "status": "benchmark", "crossings_bp": []},
        ]},
    }
    saved = tmp_path / "_audit.json"
    saved.write_text(json.dumps(audit, sort_keys=True))
    reloaded = json.loads(saved.read_text())
    restored = l3_study._persisted_audit(saved, audit)
    assert restored == reloaded == audit
    assert list(reloaded["prefix_checks"][0])[0] == "excluded_prefix_exact"
    assert list(restored["prefix_checks"][0])[0] == "series"
    for name, rows in (
        ("prefix_checks", restored["prefix_checks"]),
        ("break_even", restored["strategy_audit"]["break_even"]),
    ):
        _csv(tables / f"{name}.csv", rows)
        assert (tables / f"{name}.csv").read_bytes() == expected[name]


def test_saved_audit_refuses_changed_row_schemas(tmp_path):
    saved = tmp_path / "_audit.json"
    saved.write_text(json.dumps({"prefix_checks": [{"series": "RAW"}],
                                 "strategy_audit": {"break_even": []}}))
    computed = {"prefix_checks": [{"series": "RAW", "model": "L1+L2"}],
                "strategy_audit": {"break_even": []}}
    with pytest.raises(ValueError, match="Saved audit fields differ"):
        l3_study._persisted_audit(saved, computed)


def test_registry_reports_changed_and_missing_outputs_and_refuses_outside_paths(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    path = stage / "table.csv"
    path.write_text("mse\n0.25\n")
    expected = {"table.csv": sha256_file(path)}
    assert reproduce.verify_artifacts(stage, expected) == {
        "table.csv": {"sha256": expected["table.csv"], "match": True}}
    path.write_text("mse\n0.2500000001\n")
    assert reproduce.verify_artifacts(stage, expected)["table.csv"]["match"] is False
    missing = reproduce.verify_artifacts(stage, {"missing.csv": expected["table.csv"]})
    assert missing == {"missing.csv": {"sha256": None, "match": False}}
    with pytest.raises(ValueError, match="empty"):
        reproduce.verify_artifacts(stage, {})
    outside = tmp_path / "outside.csv"
    outside.write_text("mse\n0.25\n")
    (stage / "linked.csv").symlink_to(outside)
    for name in ("linked.csv", "../outside.csv", str(outside)):
        with pytest.raises(ValueError, match="Invalid"):
            reproduce.verify_artifacts(stage, {name: sha256_file(outside)})


def test_artifact_map_digest_hashes_the_sorted_compact_name_map():
    hashes = {"b.csv": "2", "a.csv": "1"}
    canonical = b'{"a.csv":"1","b.csv":"2"}'
    assert reproduce.artifact_map_digest(hashes) == hashlib.sha256(canonical).hexdigest()
    assert reproduce.artifact_map_digest(dict(reversed(list(hashes.items())))) == (
        reproduce.artifact_map_digest(hashes))


def test_published_files_match_their_released_digests_or_differ_only_in_timing(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(reproduce, "REPO", tmp_path)
    table = tmp_path / "results/robustness.csv"
    table.parent.mkdir(parents=True)
    table.write_text("variant,elapsed_seconds,raw_r2\ndecile,352.9,-0.02\n")
    figure = tmp_path / "figures/net_equity.png"
    figure.parent.mkdir()
    figure.write_bytes(b"pixels")
    evidence = tmp_path / "results/manifest.json"
    evidence.write_text(json.dumps({"artifacts": [
        {"path": "results/robustness.csv", "sha256": sha256_file(table)},
        {"path": "figures/net_equity.png", "sha256": sha256_file(figure)},
    ]}))
    published = tmp_path / "published.csv"
    published.write_bytes(table.read_bytes())
    monkeypatch.setattr(reproduce, "_published_bytes", lambda name: published)
    table.write_text("variant,elapsed_seconds,raw_r2\ndecile,301.0,-0.02\n")
    result = reproduce.verify_published(["results/robustness.csv", "figures/net_equity.png"],
                                        evidence)
    assert result["figures/net_equity.png"]["match"] is True
    assert result["results/robustness.csv"] == {
        "sha256": sha256_file(table), "match": False, "match_except_timing": True}
    table.write_text("variant,elapsed_seconds,raw_r2\ndecile,301.0,-0.03\n")
    assert reproduce.verify_published(["results/robustness.csv"], evidence)[
        "results/robustness.csv"]["match_except_timing"] is False


def test_reproduction_fails_on_any_mismatch_or_unexpected_missing_release():
    robustness_tables = ["results/robustness.csv", "results/cost_sensitivity.csv"]
    receipt = {
        "matches": {"portfolio_artifacts": 37}, "expected": {"portfolio_artifacts": 37},
        "holdout_map_matches": True, "published": {"results/forecast_results.csv": {}},
        "published_matches": 1, "missing_published": robustness_tables,
    }
    assert reproduce.reproduction_passed(receipt, robustness=False)
    assert not reproduce.reproduction_passed(receipt, robustness=True)
    assert reproduce.reproduction_passed({**receipt, "missing_published": []}, robustness=True)
    for change in ({"missing_published": [*robustness_tables, "results/forecast_results.csv"]},
                   {"matches": {"portfolio_artifacts": 36}},
                   {"holdout_map_matches": False},
                   {"published_matches": 0}):
        assert not reproduce.reproduction_passed({**receipt, **change}, robustness=False)


def test_reproduction_refuses_a_used_output_or_absolute_root_before_any_stage(
    tmp_path, monkeypatch,
):
    from momenta import settings as project_settings

    output = tmp_path / "output"
    output.mkdir()
    (output / "previous.txt").write_text("earlier rebuild")
    monkeypatch.setattr(reproduce, "stage_raw_downloads",
                        lambda *args: pytest.fail("staged before the output was checked"))
    with pytest.raises(ValueError, match="new or empty output"):
        reproduce.run_reproduction(tmp_path / "source", output)
    loaded = project_settings.load_settings()
    loaded["data"]["data_root"] = str(tmp_path / "absolute")
    monkeypatch.setattr(reproduce, "load_settings", lambda: loaded)
    with pytest.raises(ValueError, match="default relative data_root"):
        reproduce.run_reproduction(tmp_path / "source", tmp_path / "fresh")


@pytest.mark.parametrize("outcome", ["match", "mismatch", "interrupted"])
def test_isolated_process_preserves_checkout_on_success_mismatch_and_interruption(
    tmp_path, monkeypatch, outcome,
):
    """Use the real runner, raw staging and publisher with tiny stand-ins for model fits."""
    original = tmp_path / "source-checkout"
    shutil.copytree(reproduce.REPO / "src", original / "src")
    shutil.copytree(reproduce.REPO / "config", original / "config")
    shutil.copy2(reproduce.REPO / ".gitignore", original / ".gitignore")
    (original / "docs").mkdir()
    (original / "results").mkdir()
    released = b"mse\n0.25\n"
    table = original / "results/fixture.csv"
    table.write_bytes(released)
    manifest = {"artifacts": [{"path": "results/fixture.csv",
                                "sha256": hashlib.sha256(released).hexdigest()}]}
    (original / "results/manifest.json").write_text(json.dumps(manifest))
    source, _ = _raw(tmp_path)
    digest = hashlib.sha256(b"fixture").hexdigest()
    holdout_hashes = {"holdout.txt": digest}
    reference = {
        "data_manifest_sha256": sha256_file(source / "raw/manifest.json"),
        "portfolio_artifacts": {"portfolio.txt": digest},
        "design_artifacts": {"design.txt": digest},
        "holdout_artifacts": holdout_hashes,
        "holdout_artifact_map_sha256": reproduce.artifact_map_digest(holdout_hashes),
    }
    (original / "docs/reproduction_hashes.json").write_text(json.dumps(reference))
    # The child imports this fixture instead of fitting models; publication remains real.
    support = '''
from pathlib import Path
from momenta import checks, curate, data, final_report, frozen_holdout, pipeline, portfolios
from momenta.manifest import sha256_file
from momenta.settings import REPO

def root(settings):
    return Path(settings["data"]["data_root"])

def write(path, content=b"fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

def check(settings):
    write(REPO / "results/tables/check.csv")
    return True

def books(settings):
    write(root(settings) / "portfolio.txt")
    return True

def design(settings):
    write(root(settings) / "design.txt")
    write(REPO / "docs/TRIALS.csv")
    if OUTCOME == "interrupted":
        raise ValueError("deliberate fixture interruption")

def holdout(settings):
    stage = root(settings).resolve() / "holdout"
    path = stage / "holdout.txt"
    write(path)
    return {"execution": {"stage": str(stage),
                          "artifact_hashes": {"holdout.txt": sha256_file(path)}}}

def report(settings):
    value = b"mse\\n0.25\\n" if OUTCOME == "match" else b"mse\\n0.9\\n"
    write(REPO / "results/tables/fixture.csv", value)
    return {"published": final_report.publish_results()}

data.stage_years = lambda *args: None
curate.curate = lambda settings: None
checks.check = check
portfolios.build = books
pipeline.build_features = lambda *args: None
pipeline.run_design = design
frozen_holdout.run_holdout = holdout
final_report.PUBLISHED_TABLES = {"fixture": "fixture"}
final_report.PUBLISHED_FIGURES = {}
final_report.FIXED_RECORDS = ()
final_report.build_final_report = report
'''
    (original / "src/momenta/fixture_stages.py").write_text(
        f"OUTCOME = {outcome!r}\n" + support
    )
    runner = original / "src/momenta/reproduce.py"
    runner.write_text(runner.read_text() + "\nimport momenta.fixture_stages\n")
    subprocess.run(["git", "init", "--quiet", str(original)], check=True)
    subprocess.run(["git", "-C", str(original), "add", "."], check=True)
    subprocess.run(["git", "-C", str(original), "-c", "user.name=Fixture",
                    "-c", "user.email=fixture@example.invalid", "commit", "--quiet", "-m",
                    "Record isolated reproduction fixture"], check=True)
    # A tracked working-tree edit must also reach the copy; ignored credentials must not.
    marker = original / "src/momenta/__init__.py"
    marker.write_text(marker.read_text() + "\n# Working-tree snapshot fixture.\n")
    (original / ".env").write_text("FIXTURE_ONLY=not-a-credential\n")
    before = {p.relative_to(original): p.read_bytes() for p in original.rglob("*")
              if p.is_file() and ".git" not in p.relative_to(original).parts}
    raw_before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    monkeypatch.setattr(reproduce, "REPO", original)
    output = tmp_path / "rebuild"
    cwd = Path.cwd()
    if outcome == "interrupted":
        with pytest.raises(RuntimeError, match="disposable checkout"):
            reproduce.run_reproduction(source, output)
        assert not (output / "reproduction.json").exists()
    else:
        receipt = reproduce.run_reproduction(source, output)
        assert receipt["passed"] is (outcome == "match")
        assert receipt["published_matches"] == int(outcome == "match")
        expected = released if outcome == "match" else b"mse\n0.9\n"
        assert (output / "checkout/results/fixture.csv").read_bytes() == expected
    assert Path.cwd() == cwd
    assert (output / "checkout/src/momenta/__init__.py").read_bytes() == marker.read_bytes()
    assert not (output / "checkout/.env").exists()
    assert (output / "checkout/results/tables/check.csv").exists()
    assert (output / "checkout/docs/TRIALS.csv").exists()
    after = {p.relative_to(original): p.read_bytes() for p in original.rglob("*")
             if p.is_file() and ".git" not in p.relative_to(original).parts}
    assert after == before
    assert {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()} == (
        raw_before
    )


def test_reproduction_refuses_outputs_inside_checkout_or_data_paths_that_escape(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(reproduce, "REPO", tmp_path / "checkout")
    with pytest.raises(ValueError, match="outside the source checkout"):
        reproduce.run_reproduction(tmp_path / "source", tmp_path / "checkout/output")
    settings = reproduce.load_settings()
    settings["data"]["data_root"] = "../escape"
    monkeypatch.setattr(reproduce, "load_settings", lambda: settings)
    with pytest.raises(ValueError, match="inside the output directory"):
        reproduce.run_reproduction(tmp_path / "source", tmp_path / "output")
