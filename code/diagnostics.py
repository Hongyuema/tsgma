"""Sensitivity analyses on the common-period eligible samples."""

from pathlib import Path
import sys, json
import numpy as np, pandas as pd
from scipy import stats, linalg
import statsmodels.api as sm
from patsy import dmatrix
from empirical import corr, basis, ROOT

from audit_analysis import FOODS, OUTCOMES
from empirical import DEST

D = DEST
P = pd.read_csv(D / "annual_panel_1980_2014.csv")
M = pd.read_csv(D / "primary_means.csv")
primary = pd.read_csv(D / "primary.csv")
rows = []
joint = []
contrasts = []
for outcome in OUTCOMES:
    for food in FOODS:
        v = M.query("outcome==@outcome and exposure==@food").sort_values("Code")
        n = len(v)
        x = v.x.to_numpy() / 100
        y = v.y.to_numpy()
        z = np.c_[np.log(v.GDP), v.energy / 100]
        design = np.c_[np.ones(n), x, z]
        model = sm.OLS(y, design).fit(cov_type="HC3", use_t=True)
        ci = model.conf_int()[1]
        rank = corr(
            stats.rankdata(x),
            stats.rankdata(y),
            np.column_stack([stats.rankdata(z[:, k]) for k in range(2)]),
        )
        shape = np.asarray(dmatrix('cr(x, df=4, constraints="center")-1', {"x": x}))
        linear = sm.OLS(y, design).fit()
        flex = sm.OLS(y, np.c_[np.ones(n), shape, z]).fit()
        f, p, df = flex.compare_f_test(linear)
        omission = []
        for i in range(n):
            keep = np.arange(n) != i
            omission.append(corr(x[keep], y[keep], z[keep])["r"])
        row = dict(
            exposure=food,
            outcome=outcome,
            n=n,
            hc3_beta=model.params[1],
            hc3_lo=ci[0],
            hc3_hi=ci[1],
            hc3_p=model.pvalues[1],
            rank_r=rank["r"],
            rank_p=rank["p"],
            shape_p=p,
            omit_r_min=min(omission),
            omit_r_max=max(omission),
        )
        if outcome != "Non-HDL":
            assert ((y > 0) & (y < 100)).all()
            logit = corr(x, np.log(y / (100 - y)), z)
            row.update(logit_r=logit["r"], logit_p=logit["p"])
        rows.append(row)
    # Complete common country sample for the mutually adjusted model.
    frame = (
        M.query("outcome==@outcome")
        .pivot(index="Code", columns="exposure", values="x")
        .dropna()
    )
    meta = (
        M.query("outcome==@outcome")
        .drop_duplicates("Code")
        .set_index("Code")
        .loc[frame.index]
    )
    X = frame[FOODS].to_numpy() / 100
    Z = np.c_[np.log(meta.GDP), meta.energy / 100]
    A = np.c_[np.ones(len(X)), X, Z]
    y = meta.y.to_numpy()
    model = sm.OLS(y, A).fit(cov_type="HC3", use_t=True)
    ci = model.conf_int()
    for i, food in enumerate(FOODS):
        solo = sm.OLS(y, np.c_[np.ones(len(X)), X[:, i], Z]).fit(
            cov_type="HC3", use_t=True
        )
        j = i + 1
        aux = sm.OLS(A[:, j], np.delete(A, j, axis=1)).fit()
        vif = 1 / (1 - aux.rsquared)
        joint.append(
            dict(
                exposure=food,
                outcome=outcome,
                n=len(X),
                beta=model.params[j],
                lo=ci[j, 0],
                hi=ci[j, 1],
                p=model.pvalues[j],
                single_beta=solo.params[1],
                single_p=solo.pvalues[1],
                vif=vif,
            )
        )
    contrast = np.zeros(A.shape[1])
    contrast[1 + FOODS.index("Poultry meat")] = 0.1
    contrast[1 + FOODS.index("Red meat")] = -0.1
    res = model.t_test(contrast)
    limits = res.conf_int()[0]
    contrasts.append(
        dict(
            outcome=outcome,
            n=len(X),
            beta=float(res.effect[0]),
            lo=limits[0],
            hi=limits[1],
            p=float(res.pvalue),
        )
    )
a = pd.DataFrame(rows)
for p in ["hc3_p", "rank_p", "shape_p"]:
    a[p.replace("_p", "_q")] = stats.false_discovery_control(a[p])
# The logit sensitivity has 32 prevalence comparisons, not 48.
valid = a.logit_p.notna()
a.loc[valid, "logit_q"] = stats.false_discovery_control(a.loc[valid, "logit_p"])
a.to_csv(D / "primary_diagnostics.csv", index=False)
b = pd.DataFrame(joint)
b["q"] = stats.false_discovery_control(b.p)
b["single_q"] = stats.false_discovery_control(b.single_p)
b.to_csv(D / "primary_joint_models.csv", index=False)
c = pd.DataFrame(contrasts)
c["q"] = stats.false_discovery_control(c.p)
c.to_csv(D / "primary_substitution.csv", index=False)
# Available-case annual model: valid five-year history at every included observation,
# at least 10 eligible outcome years per unit. This is a sensitivity population.
unbalanced = []
coverage = []
for outcome in OUTCOMES:
    for food in FOODS:
        f = (
            P[["Code", "Year", food, outcome, "GDP", "Total_energy"]]
            .copy()
            .sort_values(["Code", "Year"])
        )
        f["x"] = f[food] / 100
        f["g"] = np.log(f.GDP.where(f.GDP > 0))
        f["e"] = f.Total_energy / 100
        for k in ["x", "g", "e"]:
            f["l" + k] = f.groupby("Code")[k].transform(
                lambda v: v.shift().rolling(5, min_periods=5).mean()
            )
        f = f[f.Year.between(1990, 2014)].dropna(
            subset=[outcome, "x", "g", "e", "lx", "lg", "le"]
        )
        sizes = f.groupby("Code").size()
        allowed = sizes[sizes >= 10].index
        f = f[f.Code.isin(allowed)].copy()
        codes = sorted(f.Code.unique())
        years = sorted(f.Year.unique())
        g = len(codes)
        n = len(f)
        C = pd.get_dummies(
            pd.Categorical(f.Code, categories=codes), dtype=float
        ).to_numpy()
        Y = pd.get_dummies(
            pd.Categorical(f.Year, categories=years), dtype=float
        ).to_numpy()[:, 1:]
        t = (f.Year.to_numpy() - 2002) / 12
        Z = np.c_[C, Y, C * t[:, None], f[["x", "g", "e", "lg", "le"]].to_numpy()]
        v = f[outcome].to_numpy()
        x = f.lx.to_numpy()
        Q, R, piv = linalg.qr(Z, mode="economic", pivoting=True)
        rank = np.linalg.matrix_rank(R)
        Q = Q[:, :rank]
        xr = x - Q @ (Q.T @ x)
        yr = v - Q @ (Q.T @ v)
        beta = xr @ yr / (xr @ xr)
        err = yr - beta * xr
        scores = np.asarray(
            [
                np.sum(xr[f.Code.to_numpy() == c] * err[f.Code.to_numpy() == c])
                for c in codes
            ]
        )
        se = np.sqrt(
            g / (g - 1) * (n - 1) / (n - rank - 1) * np.sum(scores * scores)
        ) / (xr @ xr)
        crit = stats.t.ppf(0.975, g - 1)
        unbalanced.append(
            dict(
                exposure=food,
                outcome=outcome,
                n=g,
                country_years=n,
                min_years=int(f.groupby("Code").size().min()),
                beta=beta,
                se=se,
                lo=beta - crit * se,
                hi=beta + crit * se,
                p=2 * stats.t.sf(abs(beta / se), g - 1),
            )
        )
        coverage.extend(
            dict(exposure=food, outcome=outcome, Code=c, years=int(k), eligible=k >= 10)
            for c, k in sizes.items()
        )
a = pd.DataFrame(unbalanced)
a["q"] = stats.false_discovery_control(a.p)
a.to_csv(D / "available_case_temporal.csv", index=False)
pd.DataFrame(coverage).to_csv(D / "available_case_coverage.csv", index=False)
print(a[["n", "country_years"]].agg(["min", "max"]).to_string())
print("available q<.05", int((a.q < 0.05).sum()))
