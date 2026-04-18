"""
Download a few IMF Article IV country reports for the eval corpus.
Replace URLS below with current Article IV PDFs from imf.org.
"""
from pathlib import Path
import httpx

from src.common.paths import PDFS_DIR, ensure_data_dirs

URLS = [
    # Four sample IMF Article IV PDFs (replace with current public URLs)
    # e.g. "https://www.imf.org/-/media/Files/Publications/CR/2024/English/1EGYEA2024001.ashx"
]


def main():
    ensure_data_dirs()
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        for u in URLS:
            name = u.rsplit("/", 1)[-1].split(".")[0] + ".pdf"
            path = PDFS_DIR / name
            if path.exists():
                print(f"skip {name}")
                continue
            print(f"download {name}")
            path.write_bytes(c.get(u).content)


if __name__ == "__main__":
    main()
