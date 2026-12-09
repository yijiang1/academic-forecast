"""Study 5: retractions for computer-generated (AI-written or machine-paraphrased) content.

Reads the Retraction Watch database (published by Crossref) and
1. counts retractions per year whose reasons include
   "Computer-Aided Content or Computer-Generated Content" (the CG reason),
2. splits them into mass clean-ups and routine retractions,
3. fits candidate trend models to the routine series and compares them
   with AICc and rolling-origin backtests,
4. forecasts 2026 to 2030 by simulation: a bootstrapped, AICc-weighted routine
   trend plus a compound Poisson model for mass clean-ups.

Usage:
    python3 study5_retractions.py --fetch            # downloads the CSV (about 70 MB) to a temp folder
    python3 study5_retractions.py path/to/retraction_watch.csv

Needs Python 3 with numpy and scipy (pip install numpy scipy).
Writes CSV summaries to data/ next to this script.
"""
import csv
import collections
import math
import os
import re
import sys
import tempfile
import urllib.request

import numpy as np
from scipy import optimize, special

COMMIT = "3617c5e402acdfe7229e33f4fa0d3463e9808753"   # Crossref snapshot of 8 Dec 2026
URL = ("https://gitlab.com/crossref/retraction-watch-data/-/raw/"
       + COMMIT + "/retraction_watch.csv")
CG = "Computer-Aided Content or Computer-Generated Content"
MASS_MIN = 50          # CG retractions by one publisher in one month
MERGE_GAP = 2          # months; same-publisher batches this close are one clean-up
FIT_YEARS = list(range(2019, 2026))   # 2026 is incomplete (entry lag), held out
FUTURE = [2026, 2027, 2028, 2029, 2030]
# Entry lag. Comparing the Crossref snapshot of 26 Nov 2025 with this one:
# routine CG retractions dated 2024 grew from 179 to 217 in their second year
# (82% recorded after one year), and those dated 2025 grew from 51 to 105
# (49% recorded by late November of the same year). All non-batch retractions
# dated 2025 were 59% recorded by then. Set ADJUST_LAG = False for raw counts.
ADJUST_LAG = True
LAG_FACTOR = {2025: 1 / 0.82}        # 2025 is now about one year old
NOWCAST_2026 = (1 / 0.59, 1 / 0.49)  # range for counts dated 2026
SIMS = 20000
SEED = 20261208
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")

AI_WORDS = re.compile(r"\b(artificial intelligence|machine learning|deep learning|"
                      r"neural networks?|large language models?|chatgpt|convolutional|"
                      r"reinforcement learning|generative ai)\b", re.I)
AI_CAPS = re.compile(r"\b(AI|LSTM|CNNs?|LLMs?)\b")


def load(path):
    rows = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            if r.get("RetractionNature", "Retraction") != "Retraction":
                continue
            try:
                m, d, y = r["RetractionDate"].split()[0].split("/")
                r["_ym"] = (int(y), int(m))
            except (ValueError, IndexError):
                continue
            try:
                r["_py"] = int(r["OriginalPaperDate"].split()[0].split("/")[2])
            except (ValueError, IndexError):
                r["_py"] = None
            r["_cg"] = CG in r["Reason"]
            r["_ai_topic"] = bool(AI_WORDS.search(r["Title"]) or AI_CAPS.search(r["Title"]))
            rows.append(r)
    return rows


def mass_cleanups(rows):
    """Publisher-months with >= MASS_MIN CG retractions, merged into clean-ups."""
    pm = collections.Counter((r["Publisher"], r["_ym"]) for r in rows if r["_cg"])
    big = sorted((p, ym) for (p, ym), n in pm.items() if n >= MASS_MIN)
    events = []
    for p, ym in big:
        idx = ym[0] * 12 + ym[1]
        if events and events[-1]["publisher"] == p and idx - events[-1]["_last"] <= MERGE_GAP:
            events[-1]["_last"] = idx
            events[-1]["months"].append(ym)
            events[-1]["size"] += pm[(p, ym)]
        else:
            events.append({"publisher": p, "months": [ym], "size": pm[(p, ym)], "_last": idx})
    keys = {(p, ym) for p, ym in big}
    return events, keys


def nb_logpmf(y, mu, alpha):
    """Negative binomial (NB2): variance = mu + alpha * mu^2."""
    r = 1.0 / alpha
    return (special.gammaln(y + r) - special.gammaln(r) - special.gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def mean_fn(name, p, t):
    x = t - 2022.0
    if name == "constant":
        return np.full_like(x, math.exp(p[0]))
    if name == "linear":
        return np.maximum(p[0] + p[1] * x, 0.5)
    if name == "exponential":
        return np.exp(p[0] + p[1] * x)
    if name == "logistic":
        k, r, t0 = math.exp(p[0]), p[1], p[2]
        return k / (1.0 + np.exp(-r * (x - t0))) + 1e-9
    raise ValueError(name)


STARTS = {
    "constant": [[4.0]],
    "linear": [[80.0, 20.0], [100.0, 10.0]],
    "exponential": [[4.0, 0.4], [4.5, 0.2]],
    "logistic": [[5.5, 1.0, 0.5], [6.0, 0.6, 1.5], [5.0, 2.0, 0.0]],
}
NPAR = {"constant": 1, "linear": 2, "exponential": 2, "logistic": 3}


def fit(name, t, y):
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    best = None
    for s in STARTS[name]:
        x0 = list(s) + [math.log(0.3)]

        def nll(q):
            mu = mean_fn(name, q[:-1], t)
            a = math.exp(min(max(q[-1], -12), 5))
            v = -np.sum(nb_logpmf(y, mu, a))
            return v if np.isfinite(v) else 1e12

        res = optimize.minimize(nll, x0, method="Nelder-Mead",
                                options={"maxiter": 20000, "xatol": 1e-7, "fatol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    k = NPAR[name] + 1
    n = len(y)
    aic = 2 * best.fun + 2 * k
    aicc = aic + (2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else float("inf"))
    p = best.x
    return {"name": name, "p": p[:-1], "alpha": math.exp(min(max(p[-1], -12), 5)),
            "nll": best.fun, "aicc": aicc, "k": k}


def nb_draw(rng, mu, alpha, size=None):
    r = 1.0 / alpha
    lam = rng.gamma(r, mu / r, size=size)
    return rng.poisson(lam)


def simulate_routine(rng, model, t, y, future, nsim):
    """Parametric bootstrap: refit on resampled history, then draw future counts."""
    t = np.asarray(t, float)
    out = np.empty((nsim, len(future)))
    mu_hist = mean_fn(model["name"], model["p"], t)
    nboot = 400
    draws_per = int(math.ceil(nsim / nboot))
    row = 0
    for b in range(nboot):
        yb = nb_draw(rng, mu_hist, model["alpha"])
        try:
            m = fit(model["name"], t, yb)
        except Exception:
            m = model
        mu_f = mean_fn(m["name"], m["p"], np.asarray(future, float))
        mu_f = np.minimum(mu_f, 1e6)
        for _ in range(draws_per):
            if row >= nsim:
                break
            out[row] = nb_draw(rng, mu_f, m["alpha"])
            row += 1
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] != "--fetch":
        path = sys.argv[1]
    else:
        path = os.path.join(tempfile.gettempdir(), "retraction_watch.csv")  # kept out of the site folder
        if not os.path.exists(path):
            print("Downloading", URL)
            urllib.request.urlretrieve(URL, path)
    os.makedirs(OUT, exist_ok=True)
    rows = load(path)
    last_date = max(r["_ym"] for r in rows)
    print(f"{len(rows)} retractions loaded; latest retraction month {last_date}")

    events, mass_keys = mass_cleanups(rows)
    years = range(2010, 2027)
    tot = collections.Counter(r["_ym"][0] for r in rows)
    cg = collections.Counter(r["_ym"][0] for r in rows if r["_cg"])
    cg_mass = collections.Counter(r["_ym"][0] for r in rows
                                  if r["_cg"] and (r["Publisher"], r["_ym"]) in mass_keys)
    ai = collections.Counter(r["_ym"][0] for r in rows if r["_ai_topic"])
    ai_cg = collections.Counter(r["_ym"][0] for r in rows if r["_ai_topic"] and r["_cg"])
    by_pub = collections.Counter(r["_py"] for r in rows if r["_cg"])

    with open(os.path.join(OUT, "retractions_cg_by_year.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year", "all_retractions", "cg_retractions", "cg_mass_cleanups",
                    "cg_routine", "ai_topic_retractions", "ai_topic_and_cg",
                    "cg_by_publication_year"])
        for y in years:
            w.writerow([y, tot[y], cg[y], cg_mass[y], cg[y] - cg_mass[y], ai[y], ai_cg[y],
                        by_pub[y]])
    with open(os.path.join(OUT, "retractions_cg_mass_cleanups.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["publisher", "first_month", "last_month", "cg_retractions"])
        for e in events:
            fm, lm = e["months"][0], e["months"][-1]
            w.writerow([e["publisher"], f"{fm[0]}-{fm[1]:02d}", f"{lm[0]}-{lm[1]:02d}", e["size"]])

    print("\nyear  all  CG  CG-mass  CG-routine  AI-topic")
    for y in years:
        print(y, tot[y], cg[y], cg_mass[y], cg[y] - cg_mass[y], ai[y])
    n_cg = sum(cg.values())
    pre = sum(v for k, v in by_pub.items() if k is not None and k <= 2022)
    print(f"\nCG retractions: {n_cg}; published in 2022 or earlier: {pre} ({pre / n_cg:.1%})")
    print("Mass clean-ups:")
    for e in events:
        print(" ", e["publisher"], e["months"][0], e["months"][-1], e["size"])

    # ---- routine trend models -------------------------------------------------
    t = np.array(FIT_YEARS, float)
    y_raw = np.array([cg[yr] - cg_mass[yr] for yr in FIT_YEARS], float)
    y = np.array([round(v * (LAG_FACTOR.get(yr, 1.0) if ADJUST_LAG else 1.0))
                  for yr, v in zip(FIT_YEARS, y_raw)], float)
    r26 = cg[2026] - cg_mass[2026]
    print(f"\nRoutine CG dated 2026 recorded so far: {r26}; nowcast of final count "
          f"{r26 * NOWCAST_2026[0]:.0f} to {r26 * NOWCAST_2026[1]:.0f}")
    names = ["constant", "linear", "exponential", "logistic"]
    fits = {n: fit(n, t, y) for n in names}
    amin = min(f["aicc"] for f in fits.values())
    raw = {n: math.exp(-0.5 * (fits[n]["aicc"] - amin)) for n in names}
    wsum = sum(raw.values())
    weights = {n: raw[n] / wsum for n in names}
    print("\nRoutine series fit on", FIT_YEARS[0], "to", FIT_YEARS[-1], ":", y.astype(int).tolist())
    for n in names:
        f_ = fits[n]
        print(f"  {n:12s} AICc {f_['aicc']:8.2f}  weight {weights[n]:.3f}  "
              f"params {np.round(f_['p'], 3).tolist()}  alpha {f_['alpha']:.3f}")

    # rolling-origin backtest: fit to T, score T+1 (and T+2)
    print("\nBacktest (fit through T, predict later years; log score = NB log density):")
    bt_rows = []
    for T in (2022, 2023, 2024):
        tt = np.array([yr for yr in FIT_YEARS if yr <= T], float)
        yy = np.array([y[FIT_YEARS.index(yr)] for yr in tt.astype(int)], float)
        for n in names + ["last value", "mean of last 3"]:
            for h in (1, 2):
                tgt = T + h
                if tgt > FIT_YEARS[-1]:
                    continue
                obs = y[FIT_YEARS.index(tgt)]
                if n == "last value":
                    mu, a = yy[-1], fits["constant"]["alpha"]
                elif n == "mean of last 3":
                    mu, a = yy[-3:].mean(), fits["constant"]["alpha"]
                else:
                    if NPAR[n] + 2 > len(yy):
                        continue
                    m = fit(n, tt, yy)
                    mu, a = float(mean_fn(n, m["p"], np.array([tgt], float))[0]), m["alpha"]
                ls = float(nb_logpmf(np.array([obs], float), np.array([max(mu, 0.5)]), a)[0])
                bt_rows.append([n, T, tgt, obs, round(mu, 1), round(ls, 2),
                                round(abs(math.log((obs + 1) / (mu + 1))), 3)])
    with open(os.path.join(OUT, "retractions_cg_backtest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "fit_through", "target_year", "observed", "predicted",
                    "log_score", "abs_log_error"])
        w.writerows(bt_rows)
    summ = collections.defaultdict(list)
    for r in bt_rows:
        summ[r[0]].append((r[5], r[6]))
    for n, v in summ.items():
        print(f"  {n:15s} n={len(v)}  mean log score {np.mean([a for a, _ in v]):7.2f}  "
              f"mean |log error| {np.mean([b for _, b in v]):.2f}")

    # ---- simulation ---------------------------------------------------------
    rng = np.random.default_rng(SEED)
    routine_sims = np.zeros((SIMS, len(FUTURE)))
    choice = rng.choice(names, size=SIMS, p=[weights[n] for n in names])
    for n in names:
        idx = np.where(choice == n)[0]
        if len(idx):
            routine_sims[idx] = simulate_routine(rng, fits[n], t, y, FUTURE, len(idx))

    # mass clean-ups: compound Poisson, rate with Jeffreys-Gamma posterior,
    # sizes resampled from the observed clean-ups. Window: Jan 2020 to last month.
    first = (2020, 1)
    expo = ((last_date[0] * 12 + last_date[1]) - (first[0] * 12 + first[1]) + 1) / 12.0
    in_win = [e for e in events if e["months"][0] >= first]
    sizes = np.array([e["size"] for e in in_win], float)
    lam_post = rng.gamma(len(in_win) + 0.5, 1.0 / expo, size=SIMS)
    mass_sims = np.zeros((SIMS, len(FUTURE)))
    for j in range(len(FUTURE)):
        nev = rng.poisson(lam_post)
        tot_n = nev.sum()
        draws = rng.choice(sizes, size=tot_n, replace=True)
        mass_sims[:, j] = np.bincount(np.repeat(np.arange(SIMS), nev), weights=draws,
                                      minlength=SIMS)
    print(f"\nMass clean-ups since 2020: {len(in_win)} in {expo:.2f} years "
          f"(rate {len(in_win) / expo:.2f} a year); sizes {sorted(sizes.astype(int).tolist())}")

    total = routine_sims + mass_sims
    # sensitivity: leave the one Hindawi-scale clean-up out of the size pool
    small = sizes[sizes < 5000]
    mass_small = np.zeros_like(mass_sims)
    for j in range(len(FUTURE)):
        nev = rng.poisson(lam_post)
        draws = rng.choice(small, size=nev.sum(), replace=True)
        mass_small[:, j] = np.bincount(np.repeat(np.arange(SIMS), nev), weights=draws,
                                       minlength=SIMS)
    total_small = routine_sims + mass_small
    q = [2.5, 10, 25, 50, 75, 90, 97.5]
    with open(os.path.join(OUT, "retractions_cg_forecast.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year", "series", "p2_5", "p10", "p25", "median", "p75", "p90", "p97_5",
                    "prob_over_1000", "prob_over_5000"])
        print("\nForecast (whole calendar years; 2026 is a forecast of the final count):")
        for j, yr in enumerate(FUTURE):
            for label, arr in (("routine", routine_sims[:, j]), ("mass", mass_sims[:, j]),
                               ("total", total[:, j]),
                               ("total_no_hindawi_scale", total_small[:, j])):
                qs = np.percentile(arr, q)
                p1k = float((arr > 1000).mean())
                p5k = float((arr > 5000).mean())
                w.writerow([yr, label] + [int(round(v)) for v in qs]
                           + [round(p1k, 3), round(p5k, 3)])
                print(f"  {yr} {label:22s} median {qs[3]:6.0f}  50% {qs[2]:5.0f}-{qs[4]:5.0f}  "
                      f"80% {qs[1]:5.0f}-{qs[5]:5.0f}  95% {qs[0]:5.0f}-{qs[6]:5.0f}  "
                      f"P(>1000) {p1k:.2f}  P(>5000) {p5k:.2f}")
    # fitted means for the chart
    with open(os.path.join(OUT, "retractions_cg_fitted.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["year"] + names + ["weighted"])
        for yr in list(FIT_YEARS) + FUTURE:
            vals = [float(mean_fn(n, fits[n]["p"], np.array([yr], float))[0]) for n in names]
            w.writerow([yr] + [round(v, 1) for v in vals]
                       + [round(sum(weights[n] * v for n, v in zip(names, vals)), 1)])


if __name__ == "__main__":
    main()
