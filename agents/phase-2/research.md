# Reading Inkling in Phase 2

**Phase 2 candidate, December 12.** We use the model’s own translator at visits 44 and 45
and v8’s learned adjustment at 46. Each visit reads only its own active state. The model
also supplies earlier blocks at that position. Our earlier tests of simple blends gave little
benefit, so we leave those blocks unused. The paired training pilot did not beat the original
adjustment on unfamiliar families.

**Phase 2 averages five dataset scores.** Three score individual questions by voting.
Another groups questions in pairs and requires both to pass. The fifth gives the judge no
options. It scores each line separately and averages the share accepted. A weak visit can
cost points there even when it usually abstains in a vote.

**Why we chose three visits for Phase 2.** On the 96-input diagnostic, visits 5, 36,
46 and 47 passed 10 questions. Visits 44–46 passed 17, matching the six-visit entry.
Across the 174 held-out inputs, reducing six visits to three raised the share of lines
containing the exact target from 28.3% to 37.7%. The family average fell from 59.2% to
57.1%, and complete pairs fell from 8 to 7 out of 38. The open-ended judge may value
different things. These figures are local tradeoffs and cannot predict our board score.
