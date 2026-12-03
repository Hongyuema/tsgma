"""Repeated-design evaluation of cumulative and model-specific screening.

The simulated direct links are benchmarks, not an assertion that marginal
associations caused by a common driver are statistically null.
"""

from pathlib import Path
import os, json
import numpy as np
import pandas as pd
from scipy import stats
from empirical import residualize, basis
from empirical import DEST

D = DEST
REPS = int(os.environ.get("TSGMA_REPS", "1000"))
G = 90
T = 30
K = 16
J = 3
SCENARIOS = [
    "no_direct_link",
    "current_only",
    "current_and_delayed",
    "delayed_only",
    "suppression",
    "opposite_scales",
    "curved_null",
    "curved_links",
    "measurement_error",
    "regional_dependence",
    "measurement_error_null",
    "regional_null",
]


def ar(rng, shape, rho=0.65):
    z = rng.normal(size=shape)
    for t in range(1, shape[1]):
        z[:, t] = rho * z[:, t - 1] + np.sqrt(1 - rho * rho) * z[:, t]
    return z


def adjust(p, method="bh"):
    order = np.argsort(p, axis=0)
    s = np.take_along_axis(p, order, axis=0)
    m = p.shape[0]
    a = (
        np.minimum.accumulate((s * m / np.arange(1, m + 1)[:, None])[::-1], axis=0)[
            ::-1
        ]
        if method == "bh"
        else np.maximum.accumulate(s * np.arange(m, 0, -1)[:, None], axis=0)
    )
    out = np.empty_like(p)
    np.put_along_axis(out, order, np.minimum(a, 1), axis=0)
    return out


def screen(r1, p1, r2, p2, b, p3):
    q1, q2, q3 = [adjust(p) for p in [p1, p2, p3]]
    first = q1 < 0.05
    second = first & (q2 < 0.05) & (r1 * r2 > 0)
    pj = np.where((r1 * r2 > 0) & (r2 * b > 0), np.maximum.reduce([p1, p2, p3]), 1.0)
    third = second & (adjust(pj, "holm") < 0.05)
    stars = np.select([third, second, first], [3, 2, 1], 0)
    return stars, q1, q2, q3


def corrs(x, y, k):
    x = x - x.mean(0)
    y = y - y.mean(0)
    r = x.T @ y / np.sqrt(np.sum(x * x, 0)[:, None] * np.sum(y * y, 0)[None, :])
    r = np.clip(r, -0.999999999, 0.999999999)
    p = 2 * stats.t.sf(abs(r) * np.sqrt((G - k - 2) / (1 - r * r)), G - k - 2)
    return r, p


def run():
    rows = []
    designrows = []
    tt = np.linspace(-1, 1, T)[None, :, None]
    target = np.eye(K, J, dtype=bool).ravel()
    crit = stats.t.ppf(0.975, G - 1)
    for rep in range(REPS):
        rng = np.random.default_rng(np.random.SeedSequence([203232, rep]))
        context = rng.normal(size=(G, 1, 1)) + 0.3 * tt + 0.35 * ar(rng, (G, T, 1))
        energy = rng.normal(size=(G, 1, 1)) + 0.2 * tt + 0.4 * ar(rng, (G, T, 1))
        # Independent residual food processes after the measured common drivers.
        xb = rng.normal(size=(G, 1, K))
        x = xb + 0.7 * context + 0.2 * energy + ar(rng, (G, T, K), 0.7)
        noise = (
            rng.normal(size=(G, 1, J))
            + 0.55 * context
            + 0.35 * energy
            + rng.normal(size=(G, 1, J)) * tt
            + ar(rng, (G, T, J), 0.7)
        )
        curve = rng.normal(size=(G, 1, 1)) * (tt * tt - np.mean(tt * tt))
        region = np.arange(G) % 6
        shock = ar(rng, (6, T, 1), 0.8)[region]
        xvariants = [x, x + 0.8 * curve, x + 0.45 * ar(rng, (G, T, K)), x + 0.7 * shock]
        cvariants = [context, context, context + 0.7 * ar(rng, (G, T, 1)), context]
        hist = lambda a: np.mean([a[:, 5 - j : T - j] for j in range(1, 6)], axis=0)
        ybase = noise[:, 5:]
        now = x[:, 5:, :J]
        lag = hist(x)[:, :, :J]
        ys = [
            ybase,
            ybase + 0.4 * now,
            ybase + 0.4 * now + 0.4 * lag,
            ybase + 0.4 * lag,
            ybase - 2.55 * context[:, 5:] + 0.4 * now + 0.4 * lag,
            ybase - 1.5 * xb[:, :, :J] + 0.4 * now + 0.4 * lag,
            ybase + 0.8 * curve[:, 5:],
            ybase + 0.8 * curve[:, 5:] + 0.4 * now + 0.4 * lag,
            ybase + 0.4 * now + 0.4 * lag,
            ybase + 0.7 * shock[:, 5:] + 0.4 * now + 0.4 * lag,
            ybase,
            ybase + 0.7 * shock[:, 5:],
        ]
        groups = [(0, [0, 1, 2, 3, 4, 5]), (1, [6, 7]), (2, [8, 10]), (3, [9, 11])]
        for v, indices in groups:
            xx = xvariants[v]
            cc = cvariants[v]
            ee = energy
            z = np.c_[
                np.ones(G), np.log(np.exp(cc[:, 5:, 0]).mean(1)), ee[:, 5:, 0].mean(1)
            ]
            xm = xx[:, 5:].mean(1)
            yc = np.concatenate([ys[s] for s in indices], axis=-1)
            ym = yc.mean(1)
            r1, p1 = corrs(xm, ym, 0)
            xr = xm - z @ np.linalg.lstsq(z, xm, rcond=None)[0]
            yr = ym - z @ np.linalg.lstsq(z, ym, rcond=None)[0]
            r2, p2 = corrs(xr, yr, 2)
            controls = [
                xx[:, 5:],
                np.broadcast_to(cc[:, 5:], (G, T - 5, K)),
                np.broadcast_to(ee[:, 5:], (G, T - 5, K)),
                np.broadcast_to(hist(cc), (G, T - 5, K)),
                np.broadcast_to(hist(ee), (G, T - 5, K)),
            ]
            raw = np.stack([hist(xx), *controls], axis=-1)
            for kind in ["linear", "spline"]:
                X = (
                    residualize(raw.reshape(G, T - 5, -1), kind)
                    .reshape(G * (T - 5), K, 6)
                    .transpose(1, 0, 2)
                )
                Y = residualize(yc, kind).reshape(G * (T - 5), -1)
                inv = np.linalg.inv(np.einsum("fnk,fnl->fkl", X, X))
                pinv = np.einsum("fkl,fnl->fkn", inv, X)
                b = pinv @ Y
                err = Y[None, :, :] - np.einsum("fnk,fks->fns", X, b)
                scores = np.sum(
                    pinv[:, 0, :].reshape(K, G, T - 5, 1)
                    * err.reshape(K, G, T - 5, -1),
                    axis=2,
                )
                rank = G + (T - 5) - 1 + (G - 1) * basis(T - 5, kind).shape[1] + 6
                factor = G / (G - 1) * (G * (T - 5) - 1) / (G * (T - 5) - rank)
                se = np.sqrt(factor * np.sum(scores * scores, axis=1))
                p3 = 2 * stats.t.sf(abs(b[:, 0, :] / se), G - 1)
                # Arrays are food-major; each 48-test family contains all 16 foods and 3 outcomes.
                for j, s in enumerate(indices):
                    sl = slice(j * J, (j + 1) * J)
                    a1, a2, c1, c2, bb, pp, ss = [
                        a[:, sl].reshape(48, 1)
                        for a in [r1, r2, p1, p2, b[:, 0, :], p3, se]
                    ]
                    star, q1, q2, q3 = screen(a1, c1, a2, c2, bb, pp)
                    star = star[:, 0]
                    for label, mask in [("designated", target), ("other", ~target)]:
                        row = dict(
                            rep=rep,
                            scenario=SCENARIOS[s],
                            trend=kind,
                            group=label,
                            n=int(mask.sum()),
                            **{
                                f"grade_{g}": int(np.sum(star[mask] == g))
                                for g in range(4)
                            },
                        )
                        row.update(
                            adjusted=int((q2[:, 0][mask] < 0.05).sum()),
                            temporal=int((q3[:, 0][mask] < 0.05).sum()),
                            adjusted_missed_by_crude=int(
                                (
                                    (q1[:, 0][mask] >= 0.05) & (q2[:, 0][mask] < 0.05)
                                ).sum()
                            ),
                            temporal_missed_by_crude=int(
                                (
                                    (q1[:, 0][mask] >= 0.05) & (q3[:, 0][mask] < 0.05)
                                ).sum()
                            ),
                            any_three=int((star[mask] == 3).any()),
                        )
                        rows.append(row)
                    truth = 0.4 if s in [2, 3, 4, 5, 7, 8, 9] else 0.0
                    for pair in np.flatnonzero(target):
                        designrows.append(
                            dict(
                                rep=rep,
                                scenario=SCENARIOS[s],
                                trend=kind,
                                pair=int(pair),
                                beta=float(bb[pair, 0]),
                                truth=truth,
                                covered=int(
                                    abs(bb[pair, 0] - truth) <= crit * ss[pair, 0]
                                ),
                                se=float(ss[pair, 0]),
                            )
                        )
        if (rep + 1) % 50 == 0:
            print("replicates", rep + 1, flush=True)
    a = pd.DataFrame(rows)
    b = pd.DataFrame(designrows)
    a.to_csv(D / "simulation_replicates.csv", index=False)
    b.to_csv(D / "simulation_coefficients.csv", index=False)
    summary = []
    for (sc, tr, gr), f in a.groupby(["scenario", "trend", "group"], sort=False):
        row = dict(
            scenario=sc,
            trend=tr,
            group=gr,
            replicates=len(f),
            pairs_per_rep=int(f.n.iloc[0]),
        )
        for col in [f"grade_{i}" for i in range(4)] + [
            "adjusted",
            "temporal",
            "adjusted_missed_by_crude",
            "temporal_missed_by_crude",
        ]:
            rates = f[col] / f.n
            row[col + "_count"] = int(f[col].sum())
            row[col + "_rate"] = rates.mean()
            row[col + "_mcse"] = rates.std(ddof=1) / np.sqrt(len(f))
        row["prob_any_three"] = f.any_three.mean()
        row["any_three_mcse"] = f.any_three.std(ddof=1) / np.sqrt(len(f))
        summary.append(row)
    pd.DataFrame(summary).to_csv(D / "simulation_summary.csv", index=False)
    summary = []
    for (sc, tr), f in b.groupby(["scenario", "trend"], sort=False):
        means = (
            f.assign(error=f.beta - f.truth).groupby("rep")[["error", "covered"]].mean()
        )
        summary.append(
            dict(
                scenario=sc,
                trend=tr,
                bias=means.error.mean(),
                bias_mcse=means.error.std(ddof=1) / np.sqrt(REPS),
                coverage=means.covered.mean(),
                coverage_mcse=means.covered.std(ddof=1) / np.sqrt(REPS),
            )
        )
    pd.DataFrame(summary).to_csv(D / "simulation_performance.csv", index=False)
    (D / "simulation_design.json").write_text(
        json.dumps(
            dict(
                replicates=REPS,
                countries=G,
                history_years=T,
                outcome_years=T - 5,
                scenarios=SCENARIOS,
                seed=203232,
                random_design=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
