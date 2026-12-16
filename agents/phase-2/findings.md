# Phase 2 findings

## 12-12 review of the Phase 2 port (Claude)

- **The port reproduces.** Practice 8/10 by exact matching on 12-12 (failures: arith-10, and
  dayafter-01 and daybefore-04, where 44/45 name only "week" and 46 ranks Sunday first). The
  visit table in `log-2026-12-12-phase2.md` reproduces exactly with `research/phase2_visits.py`.
- **The visit-46 adapter emits its training labels off-distribution.** In the smoke run it
  read "Ghana, Egypt, Tokyo" at the last text token after a blue image, and "1, lose, dry,
  closed" inside the image, while 44 and 45 read "pure, blue, RGB". With three visits it casts
  a third of the votes; with six, a sixth. Phase 2 adds image and mid-input positions.
- **Dataset E does not reward fewer visits** on the public board (see the 12-13 snapshot in
  `leaderboard.md`), which weakens the main reason for cutting from six visits to three.
