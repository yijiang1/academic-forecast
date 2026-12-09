"""Productivity signals: fits, model comparison, backtests and forecasts.

Question: do fast output signals (preprints, conference submissions, code
releases) show growth above their pre-ChatGPT trend, and where are they heading?

Series (all read from the CSV snapshots in data/):
  arXiv new submissions per year          data/arxiv_yearly_submissions.csv,
                                          data/arxiv_monthly_submissions.csv
  bioRxiv new preprints per year          data/productivity_preprints_yearly.csv,
                                          data/productivity_biorxiv_monthly.csv
  GitHub repositories whose README cites  data/productivity_github_arxiv_repos.csv
    arxiv.org, per 10,000 new repositories
  NeurIPS and ICLR main-track submissions data/conference_submissions.csv
                                          (+ NeurIPS 2026 from the NeurIPS blog)

Method, for each series:
  1. Four candidate curves are fitted to log(count), so errors are
     proportional (a 5% miss counts the same at 1,000 as at 100,000):
       linear       count = a + b*t
       exponential  count = exp(a + b*t)
       logistic     count = K / (1 + exp(-r*(t - t0)))      (growth that saturates)
       break-2022   count = exp(a + b*t + c*max(0, t - 2022)) (growth rate changes
                                                              after ChatGPT)
  2. Models are compared with AICc (AIC corrected for small samples) and
     turned into Akaike weights.
  3. Rolling-origin backtest: fit to data up to year T, predict T+1, for every
     T with at least six years of history; report mean absolute % error.
  4. Counterfactual: fit linear, exponential and logistic to the years up to
     2022 only (before ChatGPT), average them by AICc weight, project to the
     latest year with a bootstrap interval, and compare with what happened.
     Actual minus projected is the 'excess' over the pre-ChatGPT trend.
  5. Forecast to 2030: residual bootstrap (2,000 draws). Each draw picks a
     model by its Akaike weight, refits it to the data plus resampled
     residuals, and adds one resampled residual to each future year. Bands are
     the 10-90% (80%) and 2.5-97.5% (95%) ranges of the draws.

Usage:  python3 productivity_signals.py      (needs numpy and scipy)
Writes: data/productivity_fits.csv, data/productivity_forecasts.csv,
        data/productivity_counterfactual.csv, and prints a summary.
"""
import csv
import math
import os

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
RNG = np.random.default_rng(20261208)
NBOOT = 2000
HORIZON = list(range(2026, 2031))


def rd(name):
    return list(csv.DictReader(open(os.path.join(DATA, name))))


def load_series():
    s = {}
    # arXiv: full years 2015-2025. 2026 is estimated from Jan-Oct growth and
    # kept out of the fits as a check.
    arx = {int(r["year"]): int(r["submissions"]) for r in rd("arxiv_yearly_submissions.csv") if not r["note"]}
    mon = {r["month"]: int(r["submissions"]) for r in rd("arxiv_monthly_submissions.csv")}
    jo = lambda y: sum(mon[f"{y}-{m:02d}"] for m in range(1, 11))
    s["arxiv"] = dict(label="arXiv submissions", data=arx, start=2015,
                      check={2026: arx[2025] * jo(2026) / jo(2025)})
    # bioRxiv: from 2018, after the server's launch years. 2026 estimated from
    # Jan-Nov growth.
    bio = {int(r["year"]): int(r["new_papers"]) for r in rd("productivity_preprints_yearly.csv")
           if r["server"] == "biorxiv" and not r["note"]}
    bm = {r["month"]: int(r["new_papers"]) for r in rd("productivity_biorxiv_monthly.csv")}
    jn = lambda y: sum(bm[f"{y}-{m:02d}"] for m in range(1, 12))
    s["biorxiv"] = dict(label="bioRxiv new preprints", data={y: v for y, v in bio.items() if y >= 2018},
                        start=2018, check={2026: bio[2025] * jn(2026) / jn(2025)})
    # GitHub: repositories created Jan-Nov whose README mentions arxiv.org,
    # per 10,000 repositories created in the same window.
    gh = {int(r["year"]): 1e4 * int(r["repos_with_arxiv_in_readme"]) / int(r["all_new_repos"])
          for r in rd("productivity_github_arxiv_repos.csv")}
    s["github"] = dict(label="GitHub repos citing arXiv per 10,000 new repos", data=gh, start=2015, check={})
    conf = {}
    for r in rd("conference_submissions.csv"):
        conf.setdefault(r["venue"], {})[int(r["year"])] = int(r["submissions"])
    neu = dict(conf["NeurIPS"]); neu[2026] = 30709
    s["neurips"] = dict(label="NeurIPS submissions", data=neu, start=2015, check={})
    s["iclr"] = dict(label="ICLR submissions", data={y: v for y, v in conf["ICLR"].items() if y >= 2018},
                     start=2018, check={2027: 40458})   # 2027: reviewed papers by 6 Nov 2026
    return s


# ---------------------------------------------------------------- models
def f_log(name, p, t):
    """log of the model's mean count at year t (t in years since 2015)."""
    if name == "linear":
        v = p[0] + p[1] * t
        return np.log(np.maximum(v, 1e-9))
    if name == "exponential":
        return p[0] + p[1] * t
    if name == "logistic":
        K, r, t0 = p
        return np.log(K) - np.log1p(np.exp(-r * (t - t0)))
    if name == "break2022":
        return p[0] + p[1] * t + p[2] * np.maximum(0, t - 7)   # 7 = 2022 - 2015
    raise ValueError(name)


NPAR = {"linear": 2, "exponential": 2, "logistic": 3, "break2022": 3}


def starts(name, t, ly):
    b, a = np.polyfit(t, ly, 1)
    y = np.exp(ly)
    if name == "linear":
        bb, aa = np.polyfit(t, y, 1)
        return [[aa, bb], [y[0], (y[-1] - y[0]) / max(t[-1] - t[0], 1)]]
    if name == "exponential":
        return [[a, b]]
    if name == "logistic":
        m = y.max()
        return [[m * k, r, t0] for k in (1.2, 2, 5, 20) for r in (0.2, 0.5, 1.0) for t0 in (t[-1], t[-1] + 5)]
    if name == "break2022":
        return [[a, b, 0.0], [a, b, 0.2]]


def bounds(name, y):
    if name == "logistic":
        return ([y.max() * 1.0001, 0.01, -20], [y.max() * 50, 5, 40])
    if name == "linear":
        return ([-np.inf, -np.inf], [np.inf, np.inf])
    return (-np.inf, np.inf)


def fit(name, t, ly):
    best = None
    for p0 in starts(name, t, ly):
        lo, hi = bounds(name, np.exp(ly))
        p0 = np.clip(p0, np.array(lo, float) + 1e-6 if np.ndim(lo) else -1e300,
                     np.array(hi, float) - 1e-6 if np.ndim(hi) else 1e300)
        try:
            r = least_squares(lambda p: f_log(name, p, t) - ly, p0, bounds=(lo, hi), max_nfev=20000)
        except Exception:
            continue
        rss = float(np.sum(r.fun ** 2))
        if best is None or rss < best[1]:
            best = (r.x, rss)
    p, rss = best
    n, k = len(t), NPAR[name] + 1                       # +1 for the error variance
    aic = n * math.log(max(rss, 1e-12) / n) + 2 * k
    aicc = aic + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else float("inf"))
    return dict(p=p, rss=rss, aicc=aicc, resid=ly - f_log(name, p, t))


def weights(fits):
    m = min(f["aicc"] for f in fits.values())
    raw = {n: math.exp(-0.5 * (f["aicc"] - m)) for n, f in fits.items()}
    z = sum(raw.values())
    return {n: v / z for n, v in raw.items()}


def boot(t, ly, fits, w, future):
    """Residual bootstrap from an AICc-weighted mix of models."""
    names = list(w)
    pw = np.array([w[n] for n in names])
    out = np.empty((NBOOT, len(future)))
    for i in range(NBOOT):
        n = names[RNG.choice(len(names), p=pw)]
        f0 = fits[n]
        res = f0["resid"] * math.sqrt(len(t) / max(len(t) - NPAR[n], 1))   # inflate for fitted params
        ystar = f_log(n, f0["p"], t) + RNG.choice(res, len(t), replace=True)
        try:
            fb = fit(n, t, ystar)
        except Exception:
            fb = f0
        out[i] = f_log(n, fb["p"], future) + RNG.choice(res, len(future), replace=True)
    return np.exp(out)


def main():
    S = load_series()
    fits_rows, fc_rows, cf_rows = [], [], []
    for key, s in S.items():
        yrs = sorted(s["data"])
        t = np.array(yrs, float) - 2015
        y = np.array([s["data"][k] for k in yrs], float)
        ly = np.log(y)
        print(f"\n== {s['label']} ({yrs[0]}-{yrs[-1]}, n={len(yrs)})")

        # 1-2: fits and AICc
        fits = {n: fit(n, t, ly) for n in NPAR}
        w = weights(fits)

        # 3: rolling-origin one-step backtest
        bt = {n: [] for n in NPAR}
        for T in range(5, len(t) - 1):
            tt, yy = t[:T + 1], ly[:T + 1]
            for n in NPAR:
                if n == "break2022" and np.sum(tt > 7) < 2:
                    continue
                try:
                    fb = fit(n, tt, yy)
                    bt[n].append(abs(math.exp(f_log(n, fb["p"], t[T + 1:T + 2])[0] - ly[T + 1]) - 1))
                except Exception:
                    pass
        for n in NPAR:
            mape = 100 * np.mean(bt[n]) if bt[n] else float("nan")
            g = (math.exp(fits[n]["p"][1]) - 1) * 100 if n in ("exponential", "break2022") else float("nan")
            g2 = (math.exp(fits[n]["p"][1] + fits[n]["p"][2]) - 1) * 100 if n == "break2022" else float("nan")
            print(f"  {n:11s} AICc {fits[n]['aicc']:7.2f}  weight {w[n]:.3f}  backtest MAPE {mape:5.1f}% "
                  f"(n={len(bt[n])})" + (f"  growth/yr {g:.1f}%" if not math.isnan(g) else "")
                  + (f" -> {g2:.1f}% after 2022" if not math.isnan(g2) else ""))
            fits_rows.append([key, n, f"{fits[n]['aicc']:.2f}", f"{w[n]:.3f}", f"{mape:.1f}", len(bt[n]),
                              "" if math.isnan(g) else f"{g:.1f}", "" if math.isnan(g2) else f"{g2:.1f}"])

        # 4: pre-ChatGPT counterfactual
        pre = t <= 7
        if pre.sum() >= 5:
            pf = {n: fit(n, t[pre], ly[pre]) for n in ("linear", "exponential", "logistic")}
            pw = weights(pf)
            post_years = [k for k in yrs if k > 2022] + sorted(s["check"])
            tp = np.array(post_years, float) - 2015
            draws = boot(t[pre], ly[pre], pf, pw, tp)
            # sensitivity: the exponential pre-2022 trend alone (usually the steeper one)
            pe = pf["exponential"]["p"]
            for j, yr in enumerate(post_years):
                actual = s["data"].get(yr, s["check"].get(yr))
                exp_only = math.exp(f_log("exponential", pe, tp[j:j + 1])[0])
                lo, med, hi = np.percentile(draws[:, j], [5, 50, 95])
                share_above = float(np.mean(draws[:, j] < actual))
                print(f"  counterfactual {yr}: actual {actual:,.0f}  pre-2022 trend {med:,.0f} "
                      f"(90% {lo:,.0f}-{hi:,.0f})  excess {100 * (actual / med - 1):+.0f}%  "
                      f"actual above {100 * share_above:.0f}% of draws"
                      + f"  | exponential-only trend {exp_only:,.0f}, excess {100 * (actual / exp_only - 1):+.0f}%"
                      + ("  [check point, not in fits]" if yr in s["check"] else ""))
                cf_rows.append([key, yr, round(actual), round(med), round(lo), round(hi),
                                f"{100 * (actual / med - 1):.1f}", f"{share_above:.3f}",
                                round(exp_only), f"{100 * (actual / exp_only - 1):.1f}",
                                "estimate or check point" if yr in s["check"] else "observed"])
            print("  pre-2022 weights: " + ", ".join(f"{n} {v:.2f}" for n, v in pw.items()))

        # 5: forecast
        fut = [h for h in HORIZON if h > yrs[-1]] or [yrs[-1] + 1]
        fut = sorted(set(fut + [2030]))
        tf = np.array(fut, float) - 2015
        draws = boot(t, ly, fits, w, tf)
        for j, yr in enumerate(fut):
            q = np.percentile(draws[:, j], [2.5, 10, 50, 90, 97.5])
            fc_rows.append([key, yr] + [round(v, 2) for v in q])
        q30 = np.percentile(draws[:, -1], [2.5, 10, 50, 90, 97.5])
        print(f"  forecast 2030: median {q30[2]:,.0f}  80% {q30[1]:,.0f}-{q30[3]:,.0f}  95% {q30[0]:,.0f}-{q30[4]:,.0f}")

    with open(os.path.join(DATA, "productivity_fits.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["series", "model", "aicc", "akaike_weight", "backtest_mape_pct", "backtest_n",
                                  "growth_per_year_pct", "growth_after_2022_pct"]] + fits_rows)
    with open(os.path.join(DATA, "productivity_forecasts.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["series", "year", "p2_5", "p10", "median", "p90", "p97_5"]] + fc_rows)
    with open(os.path.join(DATA, "productivity_counterfactual.csv"), "w", newline="") as f:
        csv.writer(f).writerows([["series", "year", "actual", "pre2022_trend_median", "p5", "p95",
                                  "excess_pct", "share_of_draws_below_actual", "exp_only_trend", "exp_only_excess_pct", "kind"]] + cf_rows)


if __name__ == "__main__":
    main()
