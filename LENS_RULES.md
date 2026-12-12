# Phase 2 lens rules

Use the [participant guide](README.md), [runner](runner/lens.py) and
[organizer rules](https://ndif.us/looped-lens-challenge/). This checklist reflects
the upstream revision `59aa1a3` merged on 2026-12-12. Earlier notes about choosing
a question mark, changing visits per prompt or intervening during the forward pass
describe Phase 1.

## Entry contract

- Name one function in `submission/submission.yaml`. List 1–10 distinct visit numbers
  from 0 to 47 in ascending order. Every question gets the same list.
- The organizer runs the model, clears the inputs and then calls
  `lens(model, h, block_states, layer)` for each listed visit. The runner supplies
  the position. It can be a text token or an image patch anywhere in the input.
- Read the active state `h` (2304 values), the set-aside `block_states` (0–4 rows
  of 2304 values) or both at this visit. A mixture of these supplied states is
  permitted. The state tensors are bfloat16 and the device can differ by visit.
- Return up to ten integer vocabulary IDs, best first. The runner converts them
  to text. An exception can fail the whole submission.
- Use model modules on the supplied state. No access to model weights, original
  prompts, images, other positions or forward-pass interventions. Never carry
  activations, logits or decisions between calls.
- Use only the supplied model. No prompt-derived answers, question lookups, answer
  tables, hidden-input extraction or question-dependent token filters. A fixed
  vocabulary filter is shared by every call. When a method is unclear, ask the
  organizers before building it.
- Keep code and static data within the NDIF request limit (about 1 MB). Fetch trained
  weights from Hugging Face once per request. Only static tensors belong in the
  request cache. Keep all credentials out of the public entry.

## Scoring and validation

The leaderboard averages five dataset scores. Three use strict plurality. A fourth
requires both questions in each pair to pass. The fifth judges individual lines
without options and averages their acceptance. A weak line can lower that score
even when it would have abstained under plurality. Local exact matching cannot
reproduce the open-ended judge.

- [ ] Confirm the manifest, function signature and device handling. Check the call
      uses only one visit and one supplied position.
- [ ] Verify the filter using `.venv/bin/python research/phase2_filter.py`.
- [ ] Run `.venv/bin/python submit.py --local` and check output completeness.
- [ ] Run `.venv/bin/python research/phase2_smoke.py` for plain and chat prompts,
      an interior image token and a text token after an image.
- [ ] Record checks and tradeoffs in `agents/`. The package limit is 200 MB,
      with 60 minutes for all five datasets.
- [ ] Get explicit approval before **each** submission. The six-hour cooldown
      also applies to entry failures. Submissions and supporting materials become
      public under MIT. Use the organizer's `submit.py` directly on this branch.
      The old `research/submit_entry.sh` targets Phase 1.
