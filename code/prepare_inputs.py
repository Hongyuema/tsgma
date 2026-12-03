"""Extract the frozen versioned archive into a repository checkout."""

from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
archive = root / "data" / "tsgma-data-v1.3.0.zip"
with ZipFile(archive) as source:
    for member in source.infolist():
        destination = (root / member.filename).resolve()
        if not destination.is_relative_to(root.resolve()):
            raise ValueError("Archive member escapes the repository")
    source.extractall(root)
print("Study inputs and reference results extracted")
