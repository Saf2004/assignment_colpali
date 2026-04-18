from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


DATA_DIR = project_root() / "data"
PDFS_DIR = DATA_DIR / "pdfs"
PAGES_DIR = DATA_DIR / "pages"
INDEX_DIR = DATA_DIR / "index"
CONFIGS_DIR = project_root() / "configs"

for d in (PDFS_DIR, PAGES_DIR, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)
