# Leaderboard notes

**Source:** `https://ndif-looped-lens-challenge.hf.space/api/leaderboard`, the public JSON that both the leaderboard and <https://waka.mx/loops> (Mihai Cosma, team waka.mx) read. To refresh, run `.venv/bin/python research/leaderboard.py`, which saves a snapshot to `research/data/leaderboard/` and prints a summary. Each entry reports only its scores, its run time and the visits it read. Nothing shows its lens or its read positions.

## How to use these notes

- **When to read them:** before choosing visits, picking the next lens idea, or deciding whether to submit. Read the newest snapshot first; the older ones are history.
- **Refreshing the data:** `.venv/bin/python research/leaderboard.py --top 15 --history 10`.
  - `--history N` prints every submission of the top N teams in time order: score, datasets, run time, flag, visits.
  - `--team "<name>"` prints one team's history; `--team "Pranav B"` is ours.
- **What the feed shows and doesn't:** it holds scores, run time, the union of visits read, and a `flagged` field. It never shows a lens, its positions or its code, so read the patterns as hints. Every idea taken from here still has to pass `LENS_RULES.md`.

## Snapshot 2026-12-13 01:24 UTC: Phase 2 (187 scored entries, 52 teams)

- **Phase 2 scores five datasets.** `research/leaderboard.py` now prints E as well; before
  12-13 it showed only A–D, so the printed overall looked inconsistent with them.
- **Top five:** Ruikai Peng 0.650 (A .72, B .91, C .65, D .93, E .04), Razor R 0.600,
  Dropout 0.599, Chili 0.591, Amr Sobhy 0.588. Median team best is about 0.47.
- **Dataset E is near zero for everyone:** 0.00–0.10 on team bests, at most 0.16 on any entry.
  It barely separates teams, so A–D decide the ranking.
- **Fewer visits do not raise E on the board.** Mean E by visit count: 3 visits 0.028
  (17 entries), 4–7 visits 0.022–0.032, 10 visits 0.032 (67 entries). Mean A–D: 3 visits
  0.546, 8 visits 0.603, 10 visits 0.576. Confounded by lens, but no sign that trimming helps.
- **Teams on our candidate's visits:** carc.ai reads [44, 45, 46] and scores 0.427 and 0.415.
  lcb0b reads [43, 44, 45] and scores 0.449–0.468. Most of the top 15 read 8–10 visits,
  almost always including 42 or 43.
- **Starter visits** (15 entries) score 0.256–0.429.
- **Us:** no Phase 2 submission yet; one slot open in the current 6-hour window.
