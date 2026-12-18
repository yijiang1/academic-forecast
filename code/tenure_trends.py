"""Tenure trend and straight-line projection for The Academic Forecast (tenure page).

Reads code/data/tenure_nces_316_80.csv (NCES Digest 2024, Table 316.80: percent of all
full-time faculty with tenure at institutions with a tenure system) and
code/data/tenure_aaup_composition.csv (AAUP fall 2023 snapshot).
Fits an ordinary least-squares line to fall 2003-2023 and projects it to 2035 with 80%
prediction intervals. This is an extrapolation of the past trend, not a model of causes.
Also works out how fast the AAUP tenure-line share fell from 2002 to 2023 and when that
pace would reach 15%.

usage: python3 tenure_trends.py   (no packages needed)
writes code/data/tenure_projection.csv
"""
import csv, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')
T80 = {13: 1.350, 14: 1.345, 15: 1.341}   # two-sided 80% t quantiles (df = n - 2)


def ols(xs, ys):
    n = len(xs); mx = sum(xs) / n; my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    a = my - b * mx
    s = math.sqrt(sum((y - a - b * x) ** 2 for x, y in zip(xs, ys)) / (n - 2))
    return a, b, s, mx, sxx, n


def main():
    rows = list(csv.DictReader(open(os.path.join(D, 'tenure_nces_316_80.csv'))))
    out = []
    for col in ('all_institutions', 'public', 'private_nonprofit'):
        pts = [(int(r['fall_year']), float(r[col])) for r in rows if int(r['fall_year']) >= 2003]
        xs, ys = zip(*pts)
        a, b, s, mx, sxx, n = ols(xs, ys)
        t = T80.get(n - 2, 1.33)
        print(f"{col}: slope {b:+.3f} pts/yr, n={n}, residual sd {s:.2f}")
        for yr in range(2024, 2036):
            f = a + b * yr
            h = t * s * math.sqrt(1 + 1 / n + (yr - mx) ** 2 / sxx)
            out.append({'series': col, 'fall_year': yr, 'fit': round(f, 2),
                        'lo80': round(f - h, 2), 'hi80': round(f + h, 2)})
            if yr in (2030, 2035):
                print(f"  {yr}: {f:.1f} (80% {f-h:.1f} to {f+h:.1f})")
    with open(os.path.join(D, 'tenure_projection.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['series', 'fall_year', 'fit', 'lo80', 'hi80'])
        w.writeheader(); w.writerows(out)

    aa = {int(r['fall_year']): r for r in csv.DictReader(open(os.path.join(D, 'tenure_aaup_composition.csv')))}
    line = lambda y: float(aa[y]['ft_tenured_pct']) + float(aa[y]['ft_tenure_track_pct'])
    for y0 in (1987, 2002):
        rate = (line(2023) - line(y0)) / (2023 - y0)
        hit = 2023 + (line(2023) - 15) / -rate
        print(f"AAUP tenure-line share {y0}-2023: {line(y0):.1f} -> {line(2023):.1f}, "
              f"{rate:+.2f} pts/yr; 15% reached about {hit:.0f}; 2035 at this pace {line(2023)+rate*12:.1f}")
    need = (line(2023) - 15) / 28
    print(f"To reach 15% by 2051 (one generation, 28 years): {-need:.2f} pts/yr")
    t2002, t2023 = int(aa[2002]['ft_tenured_n']), int(aa[2023]['ft_tenured_n'])
    tt2002, tt2023 = int(aa[2002]['ft_tenure_track_n']), int(aa[2023]['ft_tenure_track_n'])
    print(f"Counts: tenured {t2002:,} -> {t2023:,} ({(t2023/t2002-1)*100:+.1f}%), "
          f"tenure-track {tt2002:,} -> {tt2023:,} ({(tt2023/tt2002-1)*100:+.1f}%)")


if __name__ == '__main__':
    main()
