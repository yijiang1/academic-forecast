"""Study 4: Are more papers being submitted since ChatGPT (released 30 Nov 2022)?

Three series, and they measure different things:
  SUBMISSIONS  arXiv monthly submissions (arxiv.org/stats/get_monthly_submissions)
  SUBMISSIONS  main-track submissions to six large AI conferences (official venue pages where
               available, otherwise the community-compiled list at
               github.com/lixin4ever/Conference-Acceptance-Rate)
  PUBLICATIONS journal articles indexed by OpenAlex, by year and field (a proxy: journals do not
               publish submission counts)
Usage: python3 study4_submissions.py   (reads the CSV snapshots in data/)
Output: growth before and after ChatGPT, as JSON.
"""
import csv, json
from collections import defaultdict

def cagr(a, b, years):
    return round(((b / a) ** (1 / years) - 1) * 100, 1)

arx = {int(r['year']): int(r['submissions']) for r in csv.DictReader(open('data/arxiv_yearly_submissions.csv')) if not r['note']}
monthly = {r['month']: int(r['submissions']) for r in csv.DictReader(open('data/arxiv_monthly_submissions.csv'))}
jan_oct = lambda y: sum(monthly[f'{y}-{m:02d}'] for m in range(1, 11))

conf = defaultdict(dict)
for r in csv.DictReader(open('data/conference_submissions.csv')):
    conf[r['venue']][int(r['year'])] = int(r['submissions'])

art = list(csv.DictReader(open('data/openalex_articles_by_field_year.csv')))
art = {int(r['year']): {k: int(v) for k, v in r.items() if k != 'year'} for r in art}

out = {
    'arxiv': {
        'yearly_growth_2015_2022_pct': cagr(arx[2015], arx[2022], 7),
        'yearly_growth_2022_2025_pct': cagr(arx[2022], arx[2025], 3),
        'jan_oct_2026_vs_2025_pct': round((jan_oct(2026) / jan_oct(2025) - 1) * 100, 1),
        'record_month': max(monthly, key=monthly.get), 'record_count': max(monthly.values()),
    },
    'conferences': {},
    'openalex_articles': {},
}
for v, d in conf.items():
    if 2018 in d and 2022 in d:
        last = max(y for y in d if y > 2022)
        out['conferences'][v] = {
            'growth_2018_2022_pct_per_year': cagr(d[2018], d[2022], 4),
            f'growth_2022_{last}_pct_per_year': cagr(d[2022], d[last], last - 2022),
            'latest': [last, d[last]],
        }
for k in art[2019]:
    out['openalex_articles'][k] = {
        'growth_2019_2022_pct_per_year': cagr(art[2019][k], art[2022][k], 3),
        'growth_2022_2025_pct_per_year': cagr(art[2022][k], art[2025][k], 3),
        'share_2022_pct': round(art[2022][k] / art[2022]['all_articles'] * 100, 2),
        'share_2025_pct': round(art[2025][k] / art[2025]['all_articles'] * 100, 2),
    }
print(json.dumps(out, indent=1))
