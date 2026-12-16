# Phase 2 technical notes

## Phase 2 entry on 2026-12-12

The merged runner at `59aa1a3` calls `lenses.hybrid_lens(model, h, block_states, layer)`
after the forward pass and input cleanup. The manifest fixes visits 44, 45 and 46.
Only 46 uses the published v8 adapter. The other calls use the logit lens. All three
use the static filter verified by `research/phase2_filter.py`. See the
[Phase 2 checks](logs/log-2026-12-12-phase2.md) and [rules](../../LENS_RULES.md).
