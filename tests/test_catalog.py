"""Catalog: symbol resolution, coverage, and path safety (ARCHITECTURE.md 5, 10).

Symbol arguments arrive from a language model and are therefore reachable by
prompt injection. This module treats them as hostile input.
"""

from __future__ import annotations

import pytest

from conftest import SYMBOLS, requires_impl

pytestmark = requires_impl


def _catalog(root):
    from catalog import Catalog

    return Catalog(root)


# --------------------------------------------------------------------------
# Happy path
# --------------------------------------------------------------------------


def test_lists_every_provided_symbol(data_dir):
    assert sorted(_catalog(data_dir).symbols()) == SYMBOLS


def test_resolves_a_symbol_to_its_file(data_dir):
    assert _catalog(data_dir).resolve("SPY").name == "SPY.csv"


def test_ignores_non_csv_files(corpus_dir):
    """corpus_dir contains a notes.txt that must not become a symbol."""
    assert "notes" not in _catalog(corpus_dir).symbols()
    assert sorted(_catalog(corpus_dir).symbols()) == ["AAA", "BBB", "CCC", "DDD"]


def test_coverage_reports_first_and_last_date(data_dir):
    first, last = _catalog(data_dir).coverage("SPY")
    assert (first, last) == ("2024-07-22", "2026-07-17")


def test_symbol_lookup_is_case_insensitive(data_dir):
    c = _catalog(data_dir)
    assert c.resolve("spy") == c.resolve("SPY")


def test_refresh_picks_up_a_new_file(corpus_dir):
    c = _catalog(corpus_dir)
    assert "EEE" not in c.symbols()
    (corpus_dir / "EEE.csv").write_text("Date,Open,High,Low,Close,Volume\n2025-01-02,1,1,1,1,1\n")
    c.refresh()
    assert "EEE" in c.symbols()


def test_index_is_built_lazily_not_in_the_constructor(data_dir):
    """Eager metadata scanning is 28s at 1e6 files (ARCHITECTURE.md 14.2, 15.1)."""
    c = _catalog(data_dir)
    assert not c.is_built
    c.symbols()
    assert c.is_built


# --------------------------------------------------------------------------
# Unknown symbols
# --------------------------------------------------------------------------


def test_unknown_symbol_raises_typed_error(data_dir):
    from catalog import SymbolNotFound

    with pytest.raises(SymbolNotFound):
        _catalog(data_dir).resolve("NOPE")


def test_unknown_symbol_error_suggests_a_near_match(data_dir):
    """A model that typed SPX should be told about SPY (ARCHITECTURE.md 6.2)."""
    from catalog import SymbolNotFound

    with pytest.raises(SymbolNotFound) as exc:
        _catalog(data_dir).resolve("SPZ")
    assert "SPY" in str(exc.value)


def test_empty_symbol_is_rejected(data_dir):
    from catalog import SymbolNotFound

    with pytest.raises(SymbolNotFound):
        _catalog(data_dir).resolve("")


# --------------------------------------------------------------------------
# Path safety (ARCHITECTURE.md 10)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("hostile", [
    "../../../../etc/passwd",
    "../README",
    "..%2F..%2Fetc%2Fpasswd",
    "/etc/passwd",
    "/etc/passwd\x00.csv",
    "SPY/../../../etc/passwd",
    "SPY\x00",
    "....//....//etc/passwd",
    "~/.ssh/id_rsa",
    "$(whoami)",
    "SPY;rm -rf /",
    "\\\\server\\share\\file",
    "CON", "NUL",                    # Windows device names
    "." , "..", "./", "../",
    "SPY.csv",                       # the extension is not part of the symbol
    "A" * 4096,                      # overlong
    "sym\nbol",                      # newline injection into logs
])
def test_hostile_symbols_never_resolve(data_dir, hostile):
    """Resolution is a lookup in the scanned index, never path concatenation.

    os.path.join(DATA_DIR, symbol + ".csv") is the obvious implementation and it
    is an arbitrary-file-read primitive.
    """
    from catalog import SymbolNotFound

    with pytest.raises(SymbolNotFound):
        _catalog(data_dir).resolve(hostile)


def test_resolved_paths_stay_inside_the_root(data_dir):
    c = _catalog(data_dir)
    root = data_dir.resolve()
    for s in c.symbols():
        assert c.resolve(s).resolve().is_relative_to(root)


def test_symlink_escaping_the_root_is_excluded(tmp_path, data_dir):
    """A symlink out of the data directory must not become a servable symbol."""
    from catalog import SymbolNotFound

    root = tmp_path / "root"
    root.mkdir()
    (root / "REAL.csv").write_text("Date,Open,High,Low,Close,Volume\n2025-01-02,1,1,1,1,1\n")
    (root / "ESCAPE.csv").symlink_to(data_dir / "SPY.csv")

    c = _catalog(root)
    assert "REAL" in c.symbols()
    with pytest.raises(SymbolNotFound):
        c.resolve("ESCAPE")


def test_missing_data_directory_fails_clearly(tmp_path):
    c = _catalog(tmp_path / "does-not-exist")
    with pytest.raises((FileNotFoundError, NotADirectoryError, ValueError)):
        c.symbols()


def test_empty_data_directory_yields_no_symbols(tmp_path):
    assert _catalog(tmp_path).symbols() == []


def test_unsorted_file_is_excluded_when_verifying(tmp_path, unsorted_csv):
    """--verify excludes rather than serves wrong answers (ARCHITECTURE.md 4.4)."""
    from catalog import Catalog, SymbolNotFound

    c = Catalog(unsorted_csv.parent, verify=True)
    assert "UNSORTED" not in c.symbols()
    with pytest.raises(SymbolNotFound):
        c.resolve("UNSORTED")
    assert any("UNSORTED" in s for s in c.skipped)


def test_coverage_does_not_construct_a_mapping(data_dir, monkeypatch):
    """Decision 31: coverage reads plainly rather than mapping each file.

    A regression here is invisible in correctness and costs 12 s across 1e4 files,
    so it is pinned structurally rather than by timing.
    """
    import reader as reader_mod

    constructed: list[object] = []
    original = reader_mod.CsvReader.__init__

    def spy(self, path):
        constructed.append(path)
        original(self, path)

    monkeypatch.setattr(reader_mod.CsvReader, "__init__", spy)

    catalog = _catalog(data_dir)
    for symbol in catalog.symbols():
        catalog.coverage(symbol)
    assert not constructed, f"coverage mapped {len(constructed)} file(s)"


def test_verify_mode_does_construct_readers(unsorted_csv, monkeypatch):
    """The counterpart: --verify genuinely needs a full scan, so it may map."""
    from catalog import Catalog

    catalog = Catalog(unsorted_csv.parent, verify=True)
    assert "UNSORTED" not in catalog.symbols()
