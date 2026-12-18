"""High-confidence forecasts for The Academic Forecast (forecast page).

Three series that are long, official and steady enough to forecast with a narrow range,
each checked by a backtest before it is called high confidence:

1. US high school graduates to 2043, from births already recorded. Graduates in spring Y
   are modelled as births in year Y-18 times a ratio (graduates per birth). The ratio is
   carried forward unchanged (a random walk), and its year-to-year changes are resampled
   The 80% and 95% ranges are set from the backtest's own misses at the same number of
   years ahead (forecasts made from every spring 1995-2022), because resampling the
   ratio's yearly changes gave ranges that held only about half of the hidden values.
   Data: code/data/hs_graduates_nces_219_10.csv, code/data/births_us_1960_2025.csv
2. Research doctorates awarded per year to 2030 (NSF Survey of Earned Doctorates),
   using the site's trend fitting in code/trends/fit.py on 1990-2024, last 5 years held out.
   Data: code/data/sed_doctorates_1958_2024.csv
3. Share of full-time faculty with tenure at colleges with a tenure system (NCES 316.80),
   with code/trends/fit.py on fall 1993-2023, last 6 values held out.
   Data: code/data/tenure_nces_316_80.csv

usage: python3 high_confidence.py      (needs numpy and scipy)
writes code/data/hc_*.csv
"""
import csv, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')
sys.path.insert(0, os.path.join(HERE, 'trends'))
import fit  # noqa: E402

RNG = np.random.default_rng(20261218)
LAG = 18


def read(name, k, v, cast=float):
    return {int(r[k]): cast(r[v]) for r in csv.DictReader(open(os.path.join(D, name)))}


def ratio_sims(R, yrs, origin, horizons, B=2000, block=3):
    """Random walk on log(ratio) with demeaned, block-resampled yearly changes."""
    hist = [y for y in yrs if y <= origin]
    lr = np.log([R[y] for y in hist])
    steps = np.diff(lr) / np.sqrt(np.maximum(1, np.diff(hist)))
    steps = steps - steps.mean()
    H = max(horizons)
    out = np.empty((B, H))
    for b in range(B):
        idx = []
        while len(idx) < H:
            s = RNG.integers(0, len(steps) - block + 1); idx.extend(range(s, s + block))
        out[b] = lr[-1] + np.cumsum(steps[np.array(idx[:H])])
    return np.exp(out)  # column h-1 = ratio h years after the last observed year


def high_school():
    B = read('births_us_1960_2025.csv', 'year', 'births', int)
    G = read('hs_graduates_nces_219_10.csv', 'spring_year', 'graduates_total', int)
    yrs = sorted(y for y in G if y >= 1986)
    R = {y: G[y] / B[y - LAG] for y in yrs}
    # backtest
    errs, inside, total = {}, 0, 0
    naive_errs = {}
    for o in [y for y in yrs if 1995 <= y <= 2022]:
        targets = [y for y in yrs if y > o]
        sims = ratio_sims(R, yrs, o, [t - o for t in targets], B=600)
        for t in targets:
            h = t - o
            pred = R[o] * B[t - LAG]
            e = math.log(pred / G[t]); errs.setdefault(h, []).append(e)
            naive_errs.setdefault(h, []).append(math.log(G[o] / G[t]))
            lo, hi = np.percentile(sims[:, h - 1] * B[t - LAG], [10, 90])
            inside += lo <= G[t] <= hi; total += 1
    rm = lambda e: 100 * math.sqrt(sum(x * x for x in e) / len(e))
    bt = {h: (round(rm(errs[h]), 1), round(rm(naive_errs[h]), 1), len(errs[h])) for h in sorted(errs)}
    # Ranges come from how far this method missed in the backtest at the same number of
    # years ahead (absolute log errors; 80% and 95% quantiles), so they include the past
    # rise in the ratio. Check out of sample: quantiles from forecasts made in 1995-2008,
    # tested on forecasts made in 2009-2022.
    def qtab(origins):
        e = {}
        for o in origins:
            for t in [y for y in yrs if y > o]:
                e.setdefault(t - o, []).append(abs(math.log(R[o] * B[t - LAG] / G[t])))
        return {h: (float(np.quantile(v, 0.8)), float(np.quantile(v, 0.95))) for h, v in e.items() if len(v) >= 5}
    origins = [y for y in yrs if 1995 <= y <= 2022]
    Q = qtab(origins)
    early = qtab([o for o in origins if o <= 2008])
    oos_in = oos_n = 0
    for o in [o for o in origins if o >= 2009]:
        for t in [y for y in yrs if y > o]:
            if t - o in early:
                oos_n += 1; oos_in += abs(math.log(R[o] * B[t - LAG] / G[t])) <= early[t - o][0]
    hmax = max(Q)
    last = yrs[-1]
    fy = list(range(last + 1, max(B) + LAG + 1))
    rows = []
    for y in fy:
        h = y - last; q80, q95 = Q[min(h, hmax)]
        if h > hmax:
            q80 *= math.sqrt(h / hmax); q95 *= math.sqrt(h / hmax)
        p = R[last] * B[y - LAG]
        rows.append(dict(spring_year=y, births_year=y - LAG, births=B[y - LAG], point=round(p),
                         lo95=round(p * math.exp(-q95)), lo80=round(p * math.exp(-q80)),
                         hi80=round(p * math.exp(q80)), hi95=round(p * math.exp(q95))))
    peak = max(rows, key=lambda r: r['point'])
    # How often, in 37 years of data, did the ratio rise enough over k years to offset the
    # fall in births after the class of 2025 (born 2007)?
    offset = {}
    for k in range(1, 17):
        ch = [R[y + k] / R[y] - 1 for y in yrs if y + k in R]
        need = B[2007] / B[2007 + k] - 1
        offset[2025 + k] = dict(births_change_pct=round(-100 * (1 - B[2007 + k] / B[2007]), 1),
                                ratio_rise_needed_pct=round(100 * need, 1),
                                max_past_rise_pct=round(100 * max(ch), 1),
                                share_of_past_windows_that_offset=round(sum(c >= need for c in ch) / len(ch), 3),
                                windows=len(ch))
    return dict(ratio={y: round(R[y], 4) for y in yrs}, backtest=bt,
                bootstrap_coverage=(int(inside), total), out_of_sample_coverage=(int(oos_in), oos_n),
                forecast=rows, peak=peak, offset=offset)


def doctorates():
    S = read('sed_doctorates_1958_2024.csv', 'year', 'research_doctorates', int)
    t = [y for y in sorted(S) if y >= 1990]; v = [S[y] for y in t]
    r = fit.analyse(t, v, 5, list(range(2025, 2031)))
    r['t'] = t; r['v'] = v; r['H'] = 5
    return r


def tenure():
    rows = list(csv.DictReader(open(os.path.join(D, 'tenure_nces_316_80.csv'))))
    t = [int(x['fall_year']) for x in rows]; v = [float(x['all_institutions']) for x in rows]
    r = fit.analyse(t, v, 6, list(range(2024, 2036)))
    r['t'] = t; r['v'] = v; r['H'] = 6
    return r


def dump(name, header, rows):
    with open(os.path.join(D, name), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(header); w.writerows(rows)


def fitrows(r, nd=0):
    q = r['q']; f = (lambda x: round(x, nd)) if nd else (lambda x: int(round(x)))
    return [[int(y), f(q['point'][i]), f(q[2.5][i]), f(q[10][i]), f(q[50][i]), f(q[90][i]), f(q[97.5][i])]
            for i, y in enumerate(r['tf'])]


if __name__ == '__main__':
    hs = high_school()
    print('High school graduates: backtest typical miss by years ahead (ratio model, no-change model, n):')
    for h in (1, 2, 3, 5, 8, 10, 15, 18):
        if h in hs['backtest']: print(f'  {h:>2}: {hs["backtest"][h]}')
    print('  random-walk bootstrap 80% range held', hs['bootstrap_coverage'], '(too narrow, not used)')
    print('  empirical 80% range, out of sample, held', hs['out_of_sample_coverage'])
    print('  peak', hs['peak']['spring_year'], hs['peak']['point'])
    for r in hs['forecast']:
        if r['spring_year'] in (2025, 2030, 2035, 2041, 2043): print('  ', r)
    for y in (2026, 2027, 2028, 2030, 2035, 2041): print('  offset', y, hs['offset'][y])
    dump('hc_hs_graduates_forecast.csv', list(hs['forecast'][0].keys()), [list(r.values()) for r in hs['forecast']])

    for name, r, nd in (('doctorates', doctorates(), 0), ('tenure', tenure(), 1)):
        print(f'\n{name}: best {r["best"]}, 80% range held {r["coverage"]} of held-out values')
        for m in r['models']:
            print(f'   {m["name"]:<38} backtest miss', 'n/a' if m['miss'] is None else f'{100*m["miss"]:.1f}%')
        rows = fitrows(r, nd)
        for row in rows: print('  ', row)
        dump(f'hc_{name}_forecast.csv', ['year', 'point', 'lo95', 'lo80', 'median', 'hi80', 'hi95'], rows)
        hs[name] = r
    json.dump(hs, open(os.path.join(D, 'hc_results.json'), 'w'), default=float)
