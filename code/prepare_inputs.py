"""Extract frozen study inputs and reference outputs into the checkout."""
from pathlib import Path
from zipfile import ZipFile
root=Path(__file__).resolve().parents[1]
with ZipFile(root/'data/tsgma-data-v1.4.2.zip') as archive:
    for member in archive.infolist():
        if not (root/member.filename).resolve().is_relative_to(root.resolve()):
            raise ValueError('Archive member escapes repository')
    archive.extractall(root)
print('Frozen inputs and reference outputs extracted')
