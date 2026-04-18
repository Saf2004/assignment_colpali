from pathlib import Path
import pytest
from src.common.config import load_yaml, project_root
from src.common.paths import PDFS_DIR, PAGES_DIR, INDEX_DIR


def test_project_root_resolves_to_repo():
    root = project_root()
    assert (root / "configs").is_dir()
    assert (root / "src").is_dir()


def test_paths_are_under_data_dir():
    assert PDFS_DIR.name == "pdfs"
    assert PAGES_DIR.name == "pages"
    assert INDEX_DIR.name == "index"
    assert PDFS_DIR.parent == PAGES_DIR.parent == INDEX_DIR.parent


def test_load_yaml_reads_models_config():
    cfg = load_yaml("models.yaml")
    assert cfg["text_embedder"]["name"] == "BAAI/bge-small-en-v1.5"
    assert cfg["page_embedder"]["name"].startswith("vidore/")


def test_load_yaml_raises_for_empty_file(tmp_path, monkeypatch):
    empty = tmp_path / "empty.yaml"
    empty.write_text("# just a comment\n")
    import src.common.config as cfg_mod
    monkeypatch.setattr(cfg_mod, "CONFIGS_DIR", tmp_path)
    load_yaml.cache_clear()  # bust lru_cache
    with pytest.raises(ValueError, match="did not parse to a dict"):
        load_yaml("empty.yaml")
