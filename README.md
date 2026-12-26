# The Academic Forecast

A research brief on whether, how and when AI is replacing jobs in US academia, for people entering academia, working in it, or weighing a move out. It sets out research questions, data and methods, findings with charts from federal and association datasets, a role-by-role assessment, what the evidence does and does not show, limitations, three tested high-confidence forecasts with charts, a confidence rating for every forecast on the site, a labeled low-confidence forecast for AI with its assumptions, a page on implications and alternative careers, a page on jobs and sectors growing with AI, six original studies with their code and data, and trend charts with statistical forecasts.

The site is plain HTML and CSS, with no JavaScript. There is no build step and nothing to install.

The `code/` folder holds one Python script per study. Studies 1 and 4 run from the saved data in `code/data/`; study 1 can re-query OpenAlex with `--fetch`. Study 2 downloads Indeed Hiring Lab files (CC BY 4.0). Study 3 needs IPEDS files from NCES and has not been run. Study 5 (`study5_retractions.py`) reads the Retraction Watch data from Crossref's GitLab, or its saved outputs in `code/data/retractions_cg_*.csv`. Study 6 (`productivity_signals.py`) runs from `code/data/productivity_*.csv`. `code/high_confidence.py` fits and tests the three high-confidence forecasts on the Forecast page from `code/data/sed_doctorates_1958_2024.csv`, `tenure_nces_316_80.csv`, `hs_graduates_nces_219_10.csv` and `births_us_1960_2025.csv`, writing `code/data/hc_*`. `code/build_videos.py` writes the video lists from `code/data/videos.csv`. `code/trends/fit.py` fits and forecasts the trend charts on the Findings and study pages from `code/trends/series.json`, writing `results.json`; it also fits arXiv and NeurIPS, which are charted on the Study 6 page instead. The scripts need Python 3; studies 2 and 3 also need pandas (`pip install pandas`), and studies 5 and 6 and the trend fits need numpy and scipy.

## Files

```
index.html        home: short answers, abstract, main findings, links to each page
findings.html     findings with charts and tables
roles.html        who is exposed, role by role
forecast.html     high-confidence forecasts (PhDs, tenure share, high school graduates), scorecard, AI timeline (low confidence)
campus-ai.html    tracker of official AI tools that universities give students and staff
journals.html     scores journals' and conferences' AI policies, 1 (strict) to 5 (open)
tenure.html       tenure and faculty job security: the WSJ story's claims checked, tenure share, enrollment, 2026 cuts, state laws, trend to 2035
careers.html      implications and alternative paths
newjobs.html      jobs and sectors growing because of AI
videos.html       job market videos, each checked against documents or data, and the rules for using them
studies.html      index of our six original studies
study-*.html      one page per study: method, data, charts, limitations
retractions.html  study 5: retractions of AI-written papers, with a forecast to 2030
code/             analysis scripts for each study, with data snapshots in code/data/
code/trends/      trend fitting and forecasting for the trend charts
methods.html      research questions, data and methods, how we fit trends, limitations
sources.html      about this brief and all references
assets/style.css  styles shared by every page, with light and dark themes
.nojekyll         tells GitHub Pages to serve the files as they are
README.md         this file
```

## Preview it on your computer

Open `index.html` in a browser. Everything works offline except the web fonts, which fall back to system fonts.

Or run a small local server from this folder:

```
python3 -m http.server 8000
```

Then open http://localhost:8000.

## Host it on GitHub Pages

1. Create a new repository on GitHub, for example `academic-forecast`. It can be public or private, but GitHub Pages on a free account needs a public repository.
2. Upload everything in this folder to the repository's main branch, keeping the folder structure: the `assets` folder, the `code` folder and the `code/data` folder inside it. The study pages link to the scripts and data files, so those links break if `code` is left out. You can drag them into the "Add file > Upload files" page on GitHub, or use git:

   ```
   git init
   git add .
   git commit -m "First version of The Academic Forecast"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/academic-forecast.git
   git push -u origin main
   ```

3. In the repository, open Settings > Pages.
4. Under "Build and deployment", set Source to "Deploy from a branch", choose `main` and `/ (root)`, and save.
5. After a minute or two, the site is live at `https://YOUR-USERNAME.github.io/academic-forecast/`.
6. Check it: open the home page, click every item in the top menu, open each of the six study pages from Our studies and Trends, and click a script link on one of them.

`.nojekyll` is a hidden file, so a drag-and-drop upload may skip it. The site works without it; it only stops GitHub from processing the files first. The git commands above include it.

### Use your own domain (optional)

Buy a domain from any registrar, then in Settings > Pages enter it under "Custom domain" and follow GitHub's instructions for the DNS records. Tick "Enforce HTTPS" once it is available.

## Other free hosts

The same folder works on Netlify or Cloudflare Pages: create a new site and upload or connect the folder. No build command is needed, and the publish directory is the folder itself.

## Updating the content

- Each page is its own HTML file with the same top menu and footer. If you add or rename a page, update the menu in every file.
- The top menu has Home and five groups: Evidence (Findings, Who is exposed, Forecast, AI on campus, Journal AI policies, Tenure and job security), Careers (Careers, New jobs, Job market videos), Trends (Retracted AI papers, Research productivity: studies 5 and 6), Our studies (the overview of all six studies and the pages for studies 1 to 4) and About (Methods, Sources). On wide screens each group is a drop-down; on phones the whole menu sits behind one Menu button.
- The home page tower is interactive: each window opens a blackboard with that section's key points. Without JavaScript the windows are plain links to the pages.
- Study charts are inline SVG. To update one, rerun that study's script in `code/` and edit the numbers in the page to match.
- Citation numbers link to `sources.html#r1`, `sources.html#r2` and so on.
- Bar charts are HTML rows; a bar's length is its `width` percentage, so update the width along with the number.
- The faculty line chart is an inline SVG on `findings.html`.
- Each line chart (`svg.linechart`) has a phone copy right after it (`class="... lc-ph"`, 400 units wide, larger labels) that shows at 560px and below; the desktop copy has `lc-desk`. When you change a line chart, change its phone copy too.
- Trend and forecast charts (figures with `class="trend-fig"`) are drawn from `code/trends/results.json`. Rerun `fit.py` with new data and redraw them; the method and a results table are on `methods.html#trends`.
- Job market videos: add a row to `code/data/videos.csv` and run `python3 code/build_videos.py`. It fills the lists on `videos.html` and `sources.html`, and stops if a link, source number or label is wrong. A video never supplies a number, rating or forecast; add the document or data that confirms a claim to `sources.html` and cite that. Keep each video's id once it is set, because pages link to it.
- Colors and fonts are the variables at the top of `assets/style.css`.

Figures were last checked on 27 November 2026, and the study data were fetched on 28 November 2026. Labor and funding data change quickly, so recheck the linked sources before each update and change the "sources checked" date in the footer and on the Sources page.

## Note

This is an independent research brief. The role ratings and forecast are the authors' judgment. Figures are US-focused. Nothing here is financial or legal advice.
