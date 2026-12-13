# Premier League Match Predictor: auto-updating site

Twice a day, a GitHub Action does the following:
1. Downloads the latest 2026–27 Premier League results from Football-Data.co.uk (`pipeline/fetch.py`).
2. Retrains the same frozen model (always the 5,816 development matches) and recomputes Elo, last-5 form and all 380 matchups as of the latest match. It then simulates the rest of the season 20,000 times to give projected points, title, top-4 and relegation chances (`pipeline/update.py`).
3. Publishes the page to GitHub Pages, with a "Data last updated" line.

The model can't drift. The training set is pinned and a fingerprint check refuses to publish if the model ever changes.

- Run it now: **Actions → Update predictions → Run workflow**.
- Run it locally: `pip install -r requirements.txt && python pipeline/fetch.py && python pipeline/update.py`, then open `_site/index.html`.
- Edit the page in `index.html`. It's the template: GitHub fills in the data and publishes the result, so don't paste numbers into it by hand.
- New season: set `SEASON_CODE` in `fetch.py` and the season name in `update.py`, and add last season's Championship file for promoted clubs.
