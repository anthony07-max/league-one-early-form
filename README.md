# How much does the League One table after N games tell you?

Every October someone says "it's early, the table doesn't mean anything yet". This project tests that claim
on **21 seasons of EFL League One (2005-06 to 2025-26, 11,440 matches, 503 team-seasons)**: how well does the
table after 5, 10, 15 and 20 games predict where teams finish, which early-season numbers are the best
guide, and what the current 2026-27 table implies, with a Leyton Orient focus.

Author: Anthony Adusei-Poku ([@anthony07-max](https://github.com/anthony07-max))

![Early position vs final position](charts/01_position_after_n_vs_final.png)

## Key findings

| After N games | Rank correlation with final position | Average move (places) | Finished within 3 places | Moved 10+ places |
|---|---|---|---|---|
| 5 | 0.49 | 5.5 | 40% | 17.5% |
| 10 | 0.61 | 4.6 | 49% | 12.7% |
| 15 | 0.72 | 3.9 | 55% | 7.4% |
| 20 | 0.77 | 3.4 | 63% | 6.0% |

1. **After 10 games the table is a rough guide, not a verdict.** The average team still finishes 4.6 places
   from where it sat, and about 1 in 8 moves 10 or more places. Only half finish within 3 places.
2. **Early form regresses heavily to the mean.** Rest-of-season points per game (PPG) moves only 0.28 points
   for every extra point of PPG after 10 games, so about 72% of an early over- or under-performance fades.
   Teams in the top 2 after 10 games averaged 2.24 PPG but only 1.66 PPG from then on (league average 1.37).
3. **Being top 2 after 10 games is a strong but not decisive signal:** 81% of those teams finished in the top
   six and 48% were promoted (automatic or play-offs). No team in the top 2 after 10 games was relegated,
   while 43% of teams in the bottom 4 went down.
4. **Goal difference and shots on target beat points.** Predicting each season with a model fitted on the
   other 20 seasons, a combined model (PPG + goal difference per game + shots-on-target share) cuts
   rest-of-season PPG error by 8.5% compared with PPG alone after 10 games (bootstrap 95% CI 3.3% to 12.9%,
   better in 17 of 21 seasons). Goal difference alone helps too (3.7%, CI 0.5% to 7.0%).
   Out-of-sample R² for rest-of-season PPG is still only 0.21 at 10 games: most of what happens next isn't in the table.
5. **Promotion and relegation are easier to call than exact position.** At 10 games the combined model
   reaches an AUC of 0.80 for promotion and 0.80 for relegation (league position alone: 0.77 and 0.77).
6. **Leyton Orient have often been misread by their early table.** Across Orient's 12 League One seasons in
   the data, they finished on average 6.3 places away from their position after 10 games. In 2024-25 they
   were 20th after 10 games and finished 6th (78 pts); in 2007-08 they were 4th and finished 14th.

### 2026-27 so far (results to 21 Oct 2026)

![2026-27 projection](charts/07_current_season_projection.png)

Using only the table (points banked plus a predicted rest-of-season PPG from the 10-game model, with
simulation for uncertainty), **Leyton Orient (12th, 14 pts from 11 games, GD +3) project to about 63 points**
(80% range roughly 49 to 77), a median finish of 13th, a **15% chance of the top six** and a 7% chance of
the bottom four. Huddersfield (84 pts projected) and Stockport (79) lead the projection. This is a base
rate from the table alone. It knows nothing about squads, injuries, managers or fixtures.

## Data

| Source | What | Licence / terms |
|---|---|---|
| [Football-Data.co.uk](https://www.football-data.co.uk/englandm.php) | League One (division E2) results and match stats (shots, shots on target) 2005-06 to 2026-27 | Free for personal and research use, credit the site |
| [Wikipedia season pages](https://en.wikipedia.org/wiki/2025%E2%80%9326_EFL_League_One) | Official final tables, points deductions, promotion and relegation markers | CC BY-SA 4.0 |

Raw files are not committed; `src/download.py` fetches them (with retries and polite delays). Tables are
rebuilt from match results and checked against the official tables. 15 points deductions are applied, and the
curtailed 2019-20 season (decided on points per game, 23 teams after Bury's expulsion) is handled separately.

## Method

1. **Snapshots:** for every team-season, the table after exactly 5, 10, 15 and 20 games (points, goal
   difference, shot share, shots-on-target share).
2. **Accuracy of the table:** Spearman rank correlation and absolute change in places between each snapshot
   and the official final position.
3. **Predictors:** linear models of rest-of-season PPG from each metric, evaluated with
   **leave-one-season-out** validation so no season is predicted by a model that saw it. A season-level
   bootstrap gives confidence intervals for the improvement over PPG.
4. **Promotion and relegation:** logistic regression, again leave-one-season-out, scored by AUC and Brier score.
5. **Current season:** projected points = points now + predicted rest-of-season PPG x games left, with the
   historical residual spread used in a simulation to get top-6 and bottom-4 probabilities.

## Project structure

```
src/download.py      fetch Football-Data.co.uk CSVs and Wikipedia final tables into data/raw/
src/clean.py         rebuild tables, apply deductions, build N-game snapshots (data/processed/)
src/analysis.py      models, validation, bootstrap, charts/ and data/processed/results/summary.json
app/streamlit_app.py interactive explorer (position lookup, metric comparison, Orient, 2026-27)
charts/              PNG charts used in this README
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
./run_pipeline.sh                 # download, clean, analyse (re-run any time to refresh 2026-27)
streamlit run app/streamlit_app.py
```

## Limitations

- Only results and shot counts are used. There is no xG, squad value, injuries or fixture difficulty, so the
  projections are deliberately simple base rates.
- 21 seasons is 503 team-seasons, but only about 42 per position band, so exact-position probabilities are noisy.
- The 2019-20 season was cut short and decided on PPG, and points deductions change final positions; both
  are handled but add some noise.
- Shot data from Football-Data.co.uk is not an official EFL feed and may contain occasional errors.
