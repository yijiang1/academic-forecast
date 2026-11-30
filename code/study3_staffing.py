"""Study 3: Did colleges more exposed to AI cut teaching or staff jobs faster?

There is no national record of which colleges adopted AI early. This script uses a
labeled proxy instead: the share of a college's bachelor's degrees in the fields whose
teachers rank most exposed to AI in Felten, Raj and Seamans (2023): English, foreign
languages, history, communication, philosophy and religion, and the social sciences.
It measures exposure, not adoption.

Inputs: IPEDS complete data files from https://nces.ed.gov/ipeds/datacenter/DataFiles.aspx
  HD{base}.csv          institution directory (sector, degree-granting status)
  EAP{year}.csv         staff by occupational category and faculty status, for base and end years
  C{base}_A.csv         completions by program (CIP) and award level, base year
Usage:
  python3 study3_staffing.py HD2022.csv EAP2022.csv EAP2024.csv C2022_A.csv
Output: staffing change from base to end year, by exposure quartile, as JSON.
Check the EAP column codes against the dictionary file for each year before trusting results.
"""
import sys, json
import pandas as pd

hd_f, eap0_f, eap1_f, comp_f = sys.argv[1:5]
low = lambda df: df.rename(columns=str.upper)

hd = low(pd.read_csv(hd_f, encoding='latin-1'))
# Degree-granting, 4-year, public or private nonprofit (SECTOR 1 and 2)
hd = hd[(hd.SECTOR.isin([1, 2])) & (hd.DEGGRANT == 1)][['UNITID', 'INSTNM', 'SECTOR']]

def staff(path):
    e = low(pd.read_csv(path, encoding='latin-1'))
    # EAPCAT codes (IPEDS dictionary): 10000 all staff; 21000 instructional staff;
    # 21010 primarily instruction (full-time is EAPFT, part-time EAPPT).
    # Codes can change between years: confirm in the year's dictionary.
    pick = {10000: 'all_staff', 21000: 'instructional'}
    e = e[e.EAPCAT.isin(pick)]
    e = e.assign(cat=e.EAPCAT.map(pick), total=e.EAPFT.fillna(0) + e.EAPPT.fillna(0))
    w = e.pivot_table(index='UNITID', columns='cat', values='total', aggfunc='sum')
    w['non_instructional'] = w.all_staff - w.instructional
    return w

s0, s1 = staff(eap0_f), staff(eap1_f)

c = low(pd.read_csv(comp_f, encoding='latin-1', dtype={'CIPCODE': str}))
c = c[(c.AWLEVEL == 5) & (c.MAJORNUM == 1)]          # bachelor's, first major
c['cip2'] = c.CIPCODE.str.split('.').str[0].str.zfill(2)
c = c[c.cip2 != '99']                                  # drop the grand-total row
exposed = {'23', '16', '54', '09', '38', '45'}         # English, languages, history, communication, philosophy/religion, social sciences
deg = c.groupby('UNITID').CTOTALT.sum()
exp = c[c.cip2.isin(exposed)].groupby('UNITID').CTOTALT.sum()
share = (exp / deg).fillna(0).rename('exposed_share')

d = hd.set_index('UNITID').join(share, how='inner').join(s0.add_suffix('_0'), how='inner').join(s1.add_suffix('_1'), how='inner')
d = d[(d.instructional_0 >= 20) & (deg.reindex(d.index) >= 100)]   # skip very small colleges
d['quartile'] = pd.qcut(d.exposed_share, 4, labels=['Q1 least exposed', 'Q2', 'Q3', 'Q4 most exposed'])

out = {}
for q, g in d.groupby('quartile', observed=True):
    row = {'colleges': int(len(g)), 'median_exposed_share': round(float(g.exposed_share.median()), 3)}
    for k in ['instructional', 'non_instructional', 'all_staff']:
        row[k + '_change_pct'] = round(float((g[k + '_1'].sum() / g[k + '_0'].sum() - 1) * 100), 2)
    out[str(q)] = row
print(json.dumps(out, indent=1))
