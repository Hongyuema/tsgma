from pathlib import Path
import os
REPOSITORY=Path(__file__).resolve().parents[1]
DATA=Path(os.environ.get('TSGMA_DATA',REPOSITORY/'data/study'))
OUTPUT=Path(os.environ.get('TSGMA_OUTPUT',REPOSITORY/'results'))
OUTPUT.mkdir(exist_ok=True,parents=True)
