"""Compare recomputed analytical tables with the frozen manuscript results."""

from pathlib import Path
import pandas as pd
from pandas.testing import assert_frame_equal
from empirical import DEST

reference = Path(__file__).resolve().parents[1] / "reference_results/revision_2"
tables = [
    "primary",
    "primary_means",
    "primary_eligibility",
    "period_1992",
    "period_1992_means",
    "period_1992_eligibility",
    "selected_window",
    "primary_diagnostics",
    "primary_joint_models",
    "primary_substitution",
    "available_case_temporal",
]
for name in tables:
    actual = pd.read_csv(DEST / f"{name}.csv")
    expected = pd.read_csv(reference / f"{name}.csv")
    assert_frame_equal(actual, expected, check_exact=False, rtol=1e-8, atol=1e-10)
    print(f"Verified {name}: {len(actual)} rows")
