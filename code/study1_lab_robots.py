"""Study 1: How fast is research on self-driving and autonomous labs growing, and in which fields?

Data: OpenAlex (https://openalex.org), CC0. Counts of works whose title or abstract contains
an exact phrase, by publication year and by the work's primary field.

Usage:
  python3 study1_lab_robots.py            # use the snapshot CSVs in data/ (fetched 28 Nov 2026)
  python3 study1_lab_robots.py --fetch    # re-query the OpenAlex API and rewrite the snapshots
Output: JSON with counts per million works by year, and field shares for 2020-2025.
"""
import csv, json, sys, time, urllib.parse, urllib.request
from collections import defaultdict

CORE = ['self-driving laboratory', 'self-driving lab', 'autonomous laboratory', 'autonomous experimentation']
OTHER = ['laboratory automation', 'robot scientist', 'AI scientist']
YEARS = range(2010, 2026)   # 2026 left out: OpenAlex counts for the current year are incomplete and unstable
API = 'https://api.openalex.org/works'

def get(params):
    url = API + '?' + urllib.parse.urlencode(params, safe=':,"')
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            time.sleep(5)
    raise RuntimeError(url)

def fetch():
    with open('data/openalex_lab_terms_by_year.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['term', 'year', 'works'])
        for t in CORE + OTHER:
            g = get({'filter': f'title_and_abstract.search:"{t}",publication_year:2010-2025', 'group_by': 'publication_year'})
            d = {int(x['key']): x['count'] for x in g['group_by']}
            for y in YEARS: w.writerow([t, y, d.get(y, 0)])
    with open('data/openalex_all_works_by_year.csv', 'w', newline='') as f:
        g = get({'filter': 'publication_year:2010-2025', 'group_by': 'publication_year'})
        d = {int(x['key']): x['count'] for x in g['group_by']}
        w = csv.writer(f); w.writerow(['year', 'works'])
        for y in YEARS: w.writerow([y, d[y]])
    with open('data/openalex_lab_terms_by_field_2020_2025.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['term', 'field', 'works'])
        for t in CORE[:1] + CORE[2:] + ['laboratory automation']:
            g = get({'filter': f'title_and_abstract.search:"{t}",publication_year:2020-2025', 'group_by': 'primary_topic.field.id'})
            for x in g['group_by']: w.writerow([t, x['key_display_name'], x['count']])

if '--fetch' in sys.argv:
    fetch()

terms = defaultdict(dict)
for r in csv.DictReader(open('data/openalex_lab_terms_by_year.csv')):
    terms[r['term']][int(r['year'])] = int(r['works'])
total = {int(r['year']): int(r['works']) for r in csv.DictReader(open('data/openalex_all_works_by_year.csv'))}

# Core count = sum of the four phrases. A paper using two phrases is counted twice, so this is an upper bound.
core = {y: sum(terms[t].get(y, 0) for t in CORE) for y in YEARS}
per_m = {y: round(core[y] / total[y] * 1e6, 2) for y in YEARS}
auto_per_m = {y: round(terms['laboratory automation'][y] / total[y] * 1e6, 2) for y in YEARS}

fields = defaultdict(int); auto_fields = {}
for r in csv.DictReader(open('data/openalex_lab_terms_by_field_2020_2025.csv')):
    if r['term'] == 'laboratory automation':
        auto_fields[r['field']] = int(r['works'])
    else:
        fields[r['field']] += int(r['works'])
n = sum(fields.values()); na = sum(auto_fields.values())
out = {
    'core_count_by_year': core,
    'core_per_million_works': per_m,
    'lab_automation_per_million_works': auto_per_m,
    'growth_per_million_2022_to_2025': round(per_m[2025] / per_m[2022], 1),
    'core_field_share_2020_2025_pct': {k: round(v / n * 100, 1) for k, v in sorted(fields.items(), key=lambda kv: -kv[1])},
    'lab_automation_field_share_2020_2025_pct': {k: round(v / na * 100, 1) for k, v in sorted(auto_fields.items(), key=lambda kv: -kv[1])},
    'term_counts_2025': {t: terms[t][2025] for t in CORE + OTHER},
}
print(json.dumps(out, indent=1))
