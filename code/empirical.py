"""Unified annual inputs, eligibility and model-specific evidence for the R2 revision."""

from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.interpolate import CubicSpline
from statsmodels.stats.multitest import multipletests

from grade_extended_period import panel
from audit_analysis import FOODS, OUTCOMES
from third_star import grades, fit as oldfit
import os

REPOSITORY = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("TSGMA_DATA", REPOSITORY / "data/study"))
DEST = Path(os.environ.get("TSGMA_OUTPUT", REPOSITORY / "results"))
DEST.mkdir(exist_ok=True, parents=True)


def basis(t, kind):
    v = np.linspace(-1, 1, t)
    if kind == "linear":
        z = v[:, None]
    elif kind == "quadratic":
        z = np.column_stack([v, v * v])
    elif kind == "spline":
        knots = np.linspace(-1, 1, 4)
        z = CubicSpline(knots, np.eye(4), bc_type="natural")(v)
    else:
        raise ValueError(kind)
    z = z - z.mean(0)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    return u[:, s > 1e-10]


def residualize(a, kind):
    # Country and year effects; the balanced design makes these projections commute.
    d = (
        a
        - a.mean(1, keepdims=True)
        - a.mean(0, keepdims=True)
        + a.mean((0, 1), keepdims=True)
    )
    q = basis(a.shape[1], kind)
    return d - np.einsum("tk,gkj->gtj", q, np.einsum("tk,gtj->gkj", q, d))


def temporal(y, xs, kind):
    g, t = y.shape
    x = residualize(np.stack(xs, -1), kind).reshape(g * t, -1)
    v = residualize(y[:, :, None], kind).ravel()
    k = x.shape[1]
    rank = np.linalg.matrix_rank(x)
    assert rank == k
    inv = np.linalg.inv(x.T @ x)
    b = inv @ x.T @ v
    e = (v - x @ b).reshape(g, t)
    scores = np.einsum("gtk,gt->gk", x.reshape(g, t, k), e)
    modelrank = g + t - 1 + (g - 1) * basis(t, kind).shape[1] + k
    factor = g / (g - 1) * (g * t - 1) / (g * t - modelrank)
    cov = factor * inv @ scores.T @ scores @ inv
    se = np.sqrt(cov[0, 0])
    crit = stats.t.ppf(0.975, g - 1)
    return dict(
        beta=b[0],
        se=se,
        lo=b[0] - crit * se,
        hi=b[0] + crit * se,
        p=2 * stats.t.sf(abs(b[0] / se), g - 1),
        model_rank=modelrank,
    )


def corr(x, y, z=None):
    k = 0
    if z is not None:
        z = np.column_stack([np.ones(len(x)), z])
        k = z.shape[1] - 1
        x = x - z @ np.linalg.lstsq(z, x, rcond=None)[0]
        y = y - z @ np.linalg.lstsq(z, y, rcond=None)[0]
    r = stats.pearsonr(x, y).statistic
    df = len(x) - k - 2
    p = 2 * stats.t.sf(abs(r) * np.sqrt(df / max(1 - r * r, 1e-16)), df)
    delta = stats.norm.ppf(0.975) / np.sqrt(len(x) - k - 3)
    ci = np.tanh(
        np.arctanh(np.clip(r, -0.999999999, 0.999999999)) + np.array([-delta, delta])
    )
    return dict(r=r, p=p, lo=ci[0], hi=ci[1])


def analyse(data, codes, start=1990, end=2014, force=None):
    n = len(codes)
    L = 35
    rows = []
    roster = []
    means = []

    def a(k):
        return data[k].to_numpy().reshape(n, L)

    t = np.arange(start - 1980, end - 1980 + 1)
    hist = np.arange(start - 1980 - 5, end - 1980 + 1)
    for outcome in OUTCOMES:
        for food in FOODS:
            vals = {
                k: a(col)
                for k, col in [
                    ("food", food),
                    ("outcome", outcome),
                    ("GDP", "GDP"),
                    ("energy", "Total_energy"),
                ]
            }
            misses = {
                k: (~np.isfinite(v[:, t if k == "outcome" else hist])).sum(1)
                for k, v in vals.items()
            }
            good = ~np.logical_or.reduce([v > 0 for v in misses.values()])
            good &= (vals["GDP"][:, hist] > 0).all(1)
            if force is not None:
                good &= np.isin(codes, force[(food, outcome)])
            for i, c in enumerate(codes):
                roster.append(
                    dict(
                        exposure=food,
                        outcome=outcome,
                        Code=c,
                        eligible=bool(good[i]),
                        **{f"missing_{k}": int(v[i]) for k, v in misses.items()},
                    )
                )
            x, y, g, e = [vals[k][good] for k in ["food", "outcome", "GDP", "energy"]]
            cs = np.array(codes)[good]
            N = len(cs)
            xm, ym, gm, em = [v[:, t].mean(1) for v in [x, y, g, e]]
            one = corr(xm, ym)
            two = corr(xm, ym, np.c_[np.log(gm), em])
            for i, c in enumerate(cs):
                means.append(
                    dict(
                        exposure=food,
                        outcome=outcome,
                        Code=c,
                        x=xm[i],
                        y=ym[i],
                        GDP=gm[i],
                        energy=em[i],
                    )
                )
            row = dict(
                exposure=food,
                outcome=outcome,
                start=start,
                end=end,
                n=N,
                country_years=N * len(t),
                **{"crude_" + k: v for k, v in one.items()},
                **{"adjusted_" + k: v for k, v in two.items()},
            )
            x = x / 100
            e = e / 100
            g = np.log(g)
            past = lambda v: np.mean([v[:, t - j] for j in range(1, 6)], axis=0)
            xs = [past(x), x[:, t], g[:, t], e[:, t], past(g), past(e)]
            for kind in ["linear", "quadratic", "spline"]:
                v = temporal(y[:, t], xs, kind)
                row.update({kind + "_" + k: v for k, v in v.items()})
            if start == 1990:
                ref = oldfit(y[:, t], xs, np.eye(6)[0])[0]
                np.testing.assert_allclose(
                    [ref["beta"], ref["se"]],
                    [row["linear_beta"], row["linear_se"]],
                    rtol=1e-7,
                    atol=1e-10,
                )
            rows.append(row)
    df = pd.DataFrame(rows)
    for kind in ["linear", "quadratic", "spline"]:
        vals = grades(
            df.crude_p,
            df.adjusted_p,
            df.adjusted_r,
            df[kind + "_p"],
            df[kind + "_beta"],
            df.crude_r,
        )
        for key, v in zip(
            [
                "crude_q",
                "adjusted_q",
                kind + "_conjunction_p",
                kind + "_Holm",
                kind + "_stars",
            ],
            vals,
        ):
            df[key] = v
        df[kind + "_q"] = stats.false_discovery_control(df[kind + "_p"])
    df["adjustment_only"] = (df.crude_q >= 0.05) & (df.adjusted_q < 0.05)
    df["temporal_outside_crude"] = (df.crude_q >= 0.05) & (df.linear_q < 0.05)
    df["nonlinear_robust_three"] = (
        (df.linear_stars == 3)
        & (df.spline_Holm < 0.05)
        & (df.linear_beta * df.spline_beta > 0)
    )
    return df, pd.DataFrame(roster), pd.DataFrame(means)


def run():
    raw = pd.read_csv(ROOT / "annual_sources/dietary.csv")
    codes = sorted(c for c in raw.Code.dropna().unique() if len(c) == 3 and c.isalpha())
    data = panel(ROOT, codes)
    data.to_csv(DEST / "annual_panel_1980_2014.csv")
    allout = {}
    members = {}
    for name, start in [
        ("primary", 1990),
        ("period_1992", 1992),
        ("selected_window", 1994),
    ]:
        if name == "selected_window":
            continue
        df, ro, mn = analyse(data, codes, start)
        df.to_csv(DEST / (name + ".csv"), index=False)
        ro.to_csv(DEST / (name + "_eligibility.csv"), index=False)
        mn.to_csv(DEST / (name + "_means.csv"), index=False)
        members[name] = {
            (f, o): g.loc[g.eligible, "Code"].tolist()
            for (f, o), g in ro.groupby(["exposure", "outcome"])
        }
        allout[name] = dict(
            candidate_codes=len(codes),
            n_min=int(df.n.min()),
            n_max=int(df.n.max()),
            stars=df.linear_stars.value_counts().sort_index().to_dict(),
            adjustment_only=int(df.adjustment_only.sum()),
            spline_stars=df.spline_stars.value_counts().sort_index().to_dict(),
        )
    df, ro, mn = analyse(data, codes, 1992, force=members["primary"])
    df.to_csv(DEST / "period_1992_matched.csv", index=False)
    df, ro, mn = analyse(data, codes, 1994, 2004, force=members["primary"])
    df.to_csv(DEST / "selected_window.csv", index=False)
    (DEST / "summary.json").write_text(json.dumps(allout, indent=2))
    print(json.dumps(allout, indent=2))
    if True:
        frozen = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "annual_sources").iterdir()
            if p.is_file()
        }
        (DEST / "source_hashes.json").write_text(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    run()
