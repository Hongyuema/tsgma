from pathlib import Path
import sys, re, json
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from statsmodels.stats.multitest import multipletests
from empirical import temporal, basis, residualize
from simulation import adjust, screen
from empirical import DEST

D = DEST
checks = []
rng = np.random.default_rng(890231)
G, T = 12, 18
xs = [rng.normal(size=(G, T)) for j in range(6)]
y = 0.4 * xs[0] + rng.normal(size=(G, T))
C = np.repeat(np.eye(G), T, axis=0)
Y = np.tile(np.eye(T)[:, 1:], (G, 1))
for kind in ["linear", "quadratic", "spline"]:
    b = basis(T, kind)
    Z = np.column_stack(
        [
            C,
            Y,
            *[(C[:, :-1] * np.tile(b[:, j], G)[:, None]) for j in range(b.shape[1])],
            *[x.ravel() for x in xs],
        ]
    )
    model = sm.OLS(y.ravel(), Z).fit(
        cov_type="cluster",
        cov_kwds={"groups": np.repeat(np.arange(G), T), "use_correction": True},
        use_t=True,
    )
    v = temporal(y, xs, kind)
    np.testing.assert_allclose(
        [v["beta"], v["se"]], [model.params[-6], model.bse[-6]], rtol=1e-9, atol=1e-9
    )
    checks.append(
        kind + " projection agrees with explicit full-dummy cluster regression"
    )
for method, smethod in [("bh", "fdr_bh"), ("holm", "holm")]:
    p = rng.uniform(size=(48, 10))
    out = adjust(p, method)
    for j in range(10):
        np.testing.assert_allclose(out[:, j], multipletests(p[:, j], method=smethod)[1])
    checks.append(method + " simulation implementation agrees with statsmodels")
p = pd.read_csv(D / "primary.csv")
p92 = pd.read_csv(D / "period_1992.csv")
r = pd.read_csv(D / "primary_eligibility.csv")
r92 = pd.read_csv(D / "period_1992_eligibility.csv")
assert np.array_equal(r.eligible, r92.eligible)
assert p.linear_stars.value_counts().to_dict() == {0: 29, 1: 12, 2: 7}
assert (p.linear_stars == 3).sum() == 0
assert (p.spline_stars == 3).sum() == 0
checks.append("Primary sample and grade counts; period comparison verified")
for fig, outcome in zip([2, 3, 4], ["Non-HDL", "Diabetes1992-2014", "Hypertension"]):
    f = p[p.outcome == outcome]
    for j, row in enumerate(f.itertuples(), 1):
        s = (
            Path(__file__).resolve().parents[1] / "artwork/prism" / f"fit_{fig}_{j}.txt"
        ).read_text()
        r2 = float(re.search(r'R squared"\s+([\d.Ee+-]+)', s).group(1))
        n = int(re.search(r'Number of X values"\s+(\d+)', s).group(1))
        assert n == row.n
        assert abs(r2 - row.crude_r**2) < max(6e-5, abs(r2) * 6e-4), (
            fig,
            j,
            r2,
            row.crude_r**2,
        )
checks.append(
    "All 48 native Prism fits agree with the analytical country counts and R-squared values"
)
s = pd.read_csv(D / "simulation_replicates.csv")
assert len(s) == 1000 * 12 * 2 * 2
assert (s[["grade_" + str(i) for i in range(4)]].sum(axis=1) == s.n).all()
assert s.rep.nunique() == 1000
summary = pd.read_csv(D / "simulation_summary.csv")
assert len(summary) == 48
checks.append(
    "All 48,000 simulation records retain complete zero-to-three grade distributions"
)
for f in ["primary", "period_1992", "selected_window"]:
    v = pd.read_csv(D / (f + ".csv"))
    for kind in ["linear", "quadratic", "spline"]:
        for k in ["crude", "adjusted", kind]:
            np.testing.assert_allclose(
                v[k + "_q"], multipletests(v[k + "_p"], method="fdr_bh")[1]
            )
        np.testing.assert_allclose(
            v[kind + "_Holm"],
            multipletests(v[kind + "_conjunction_p"], method="holm")[1],
        )
checks.append("All empirical testing families independently recalculated")
(D / "validation.json").write_text(json.dumps({"passed": checks}, indent=2))
print("\n".join(checks))
