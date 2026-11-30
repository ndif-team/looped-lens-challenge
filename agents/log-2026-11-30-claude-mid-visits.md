# 2026-11-30: middle visits (branch `idea/mid-visits`)

- **Why:** the 11-30 leaderboard snapshot (`agents/leaderboard.md`): entries that read 34–40 score 7–10 points above those that do not; 43–46 go with −9 to −10. v8 reads 24, 36, 43–47.
- **No new collection was needed:** `research/collect_states.py` had already saved visits 30–47 at the read position and the `?`.
- **`research/mid_lens.py`** trains one read-position lens per visit 30–47 (rank 64, 40 epochs, first + broad training sets; weights in `research/data/answer_lens-mid.safetensors`, not published) and scores single visits, fixed designs and a greedy search on held-out families, dev chat and dev plain.
- **Result: a dead end for our lens type.** Details in `agents/findings.md`. Held-out families: v8 0.561; the leaders' visits 0.14–0.24; the best mixed design ties v8. The leaders' advantage at 34–41 comes from run-on lenses (`agents/methods.md`, cherry-picked as 49465da), which we do not build until the organizers rule on them.
- **Open, in order:**
  1. read chat questions at the last `?` for every visit (states collected; uncontested);
  2. a loss against the four wrong options;
  3. training only on prompts the model answers correctly (needs one collection);
  4. WorkspaceBench's Inkling data as extra training questions;
  5. run-on lenses only after a Discord answer, with our own swap audit.
