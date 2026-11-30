"""Study 2: AI in job postings, and postings for research and teaching jobs.
Data: Indeed Hiring Lab, CC BY 4.0.
  AI_posting.csv  (github.com/hiring-lab/ai-tracker): share of US postings mentioning AI terms, daily.
  job_postings_by_sector_US.csv (github.com/hiring-lab/job_postings_tracker): postings index by sector, Feb 1 2020 = 100.
Usage: python3 study2_job_ads.py AI_posting.csv job_postings_by_sector_US.csv aggregate_job_postings_US.csv
"""
import sys, json
import pandas as pd
ai_f, sec_f, agg_f = sys.argv[1:4]
ai = pd.read_csv(ai_f); ai = ai[ai.jobcountry == 'US'].copy(); ai['date'] = pd.to_datetime(ai.date)
sec = pd.read_csv(sec_f); sec = sec[sec.variable == 'total postings'].copy(); sec['date'] = pd.to_datetime(sec.date)
agg = pd.read_csv(agg_f); agg = agg[agg.variable == 'total postings'].copy(); agg['date'] = pd.to_datetime(agg.date)
agg['display_name'] = 'All postings'; agg = agg.rename(columns={'indeed_job_postings_index_SA': 'indeed_job_postings_index'})
sec = pd.concat([sec[['date','display_name','indeed_job_postings_index']], agg[['date','display_name','indeed_job_postings_index']]])
keep = ['All postings','Scientific Research & Development','Education & Instruction','Social Science','Data & Analytics','Software Development']
# Monthly averages
ai_m = ai.set_index('date').AI_share_postings.resample('MS').mean()
sec_m = sec[sec.display_name.isin(keep)].groupby(['display_name', pd.Grouper(key='date', freq='MS')]).indeed_job_postings_index.mean().unstack(0)
out = {'ai_share_monthly': {d.strftime('%Y-%m'): round(v, 3) for d, v in ai_m.items() if d.year >= 2019}}
def at(m): return sec_m.loc[m]
base, last = pd.Timestamp('2022-11-01'), sec_m.index.max()
out['sector_index_nov2022'] = at(base).round(1).to_dict()
out['sector_index_last'] = at(last).round(1).to_dict(); out['last_month'] = last.strftime('%Y-%m')
out['sector_change_since_nov2022_pct'] = ((at(last) / at(base) - 1) * 100).round(1).to_dict()
out['sector_index_quarterly'] = {c: {d.strftime('%Y-%m'): round(v, 1) for d, v in sec_m[c].iloc[::3].items()} for c in keep}
yr = ai.assign(y=ai.date.dt.year).groupby('y').AI_share_postings.mean().round(2).to_dict()
out['ai_share_yearly_mean'] = yr
print(json.dumps(out, indent=1, default=str))
