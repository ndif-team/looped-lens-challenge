<p align="center">
  <img src="assets/flower.svg" alt="The flower mark of the Looped Lens Challenge" width="120">
</p>

# The Looped Lens Challenge

Build the lens that best reads [Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini).
A lens looks at the model's internal state at one token of a prompt and says, in
tokens, what the model is computing there. This repository holds the starter
lens, the tools to run and submit one, and the leaderboard's own code. The
[challenge page](https://ndif.us/looped-lens-challenge/) has the background and
the dates, and the [leaderboard](https://ndif-looped-lens-challenge.hf.space/)
shows the standings.

Your lens runs on [NDIF](https://ndif.us), which hosts the model, so you do not
need a GPU.

## Setup

1. Get an NDIF API key at [login.ndif.us](https://login.ndif.us).
2. Register for the challenge with the [registration and waitlist form](https://forms.gle/enBNFNUBDj5SWvfC9).
   Use the email your key was created with. Compute is limited, so later
   registrations go on a waitlist. Until your account is admitted you can run
   your lens locally but not submit it.
3. Install this repository with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/ndif-team/looped-lens-challenge && cd looped-lens-challenge
uv sync                      # the competition environment, in .venv
source .venv/bin/activate
export NDIF_API_KEY=...      # or save it in nnsight
```

If you work with a coding agent, install NDIF's [agent skills](https://github.com/ndif-team/skills)
for nnsight. [`AGENTS.md`](AGENTS.md) tells the agent how to work in this
repository.

## Taking part

```bash
python submit.py --local                  # run submission/ on the practice questions and score it
python submit.py --team "My Team" --wait  # submit; the team name is needed the first time only
python submit.py --status                 # your submissions
```

`submission/` is what you edit and what gets uploaded. It ships with a logit
lens, so these commands work before you change anything.

A team is one NDIF account. The [leaderboard](https://ndif-looped-lens-challenge.hf.space/)
shows each team's best submission.

On the leaderboard's page, under "Your submissions", the × beside a finished
submission takes it off the leaderboard and out of your list for good. It
still counts against your submission limit. The × is there while the
submission's phase is open: a closed phase's leaderboard no longer changes.

## The questions

A question is a prompt on which the model has to work something out that it
never writes down. That something is the question's *intermediate*, and a lens
passes the question by surfacing it. One of the practice questions:

| Prompt | Intermediate |
|---|---|
| What sport does the athlete Sidney Crosby play? Answer in one word. | `hockey`, the answer, read before the model has started to write it. |

There are two sets:

- **Practice:** 10 questions with their answers, in the dataset
  [`NDIF/looped-lens-challenge-test`](https://huggingface.co/datasets/NDIF/looped-lens-challenge-test).
  `python submit.py --local` runs on these.
- **Scored:** five datasets of questions, which you cannot see. The
  leaderboard runs your lens on each of them and shows them as Dataset A to
  Dataset E. They include kinds of question that the practice set does not
  have.

The practice questions are simple tasks whose intermediate is a single token.
The scored datasets also hold harder ones.

A question has these fields. The leaderboard reads them; your lens is never
given the question.

| Field | What it is |
|---|---|
| `id` | Which question this is. |
| `model_input` | The exact string the model is run on, tokenized with no special tokens added. |
| `read_position` | The index of the token at which the model's state is read. In the practice questions it is the last token. |
| `read_token` | That token's text, as a check on the tokenization. |
| `prompt` | The question in plain words. `model_input` is this, as it is or wrapped in the model's chat format. |

## Writing a lens

An entry is two things in `submission/`: a lens, which is one Python function,
and `submission.yaml`, which names that function and the layer visits it reads.

```yaml
lens: lenses.logit_lens       # module.function, a module of submission/
layers: [12, 24, 36, 44, 47]  # the layer visits to read
```

```python
def logit_lens(model, h, block_states, layer):
    scores = model.lm_head(model.model.language_model.norm(h))
    return scores.float().topk(10).indices
```

The leaderboard runs the model; your entry does not. For each question it runs
one forward pass on NDIF and then, still on NDIF, calls your lens once per layer
visit you listed, with the model's state at the question's read position. It
writes the readouts itself.

| File | What it is |
|---|---|
| [`submission/submission.yaml`](submission/submission.yaml) | Names the lens and the layer visits it reads. |
| [`submission/lenses.py`](submission/lenses.py) | The lens, a function that executes on NDIF beside the model. Yours goes here. The docstring at its top has the details. |

**The model is looped.** It has 24 layers, and layers 6 to 17 run three times in
every forward pass. A token therefore passes through 48 *layer visits*, numbered
0 to 47 in the order they run. The challenge page calls them effective layers.
The model also sets its state aside every six layers and starts the next block
afresh, so a layer visit is given two things: the running state of the current
block, and the states set aside by the blocks before it. Your lens gets both.

**What your lens is given,** in each call:

| Argument | What it is |
|---|---|
| `model` | The model on NDIF, an `nnsight.TransformersModel`. |
| `h` | The running state of the current block as it enters the layer visit, at the question's read position. A tensor of shape [2304]. |
| `block_states` | The states set aside by the blocks before it, at the same position, oldest first. A tensor of shape [blocks, 2304], with 0 to 4 blocks. |
| `layer` | The layer visit's number, 0 to 47. |

Both tensors are `torch.bfloat16`, carry no gradient, and are on the GPU of the
layer they were read at, which is not the same GPU for every visit.

**What you choose:**

- which layer visits to read: up to 10, the same for every question;
- what the lens computes from what it is given: `h`, `block_states` or both,
  and differently for each layer visit if you like.

The read position is not yours to choose: each question sets its own. The lens
is not given the prompt, another position, or which question it is reading, and
the forward pass is over when it is called, so it cannot change it.

**What you hand back:** token ids of the model's vocabulary, best first, as a
tensor of integers or a list of `int`. The first 10 are used. The leaderboard
writes each id out as that token's text, and those tokens are what is scored.

| Rule | What breaking it costs |
|---|---|
| `submission.yaml` has a `lens` and a `layers` entry, and `lens` is `module.function` for a module in `submission/` | `submit.py` refuses the entry and says what is wrong. |
| `layers` lists 1 to 10 layer visits, whole numbers in ascending order, none twice | The same. |
| The module has that function, and every layer visit is between 0 and 47 | The run stops before it reads anything, and the submission fails. |
| Every call returns integer token ids of the model's vocabulary, without raising | The whole submission fails. |
| At most 10 token ids per call, best first | Ids after the tenth are ignored. |

**Trained weights** reach NDIF through the Hugging Face Hub. Publish them from
your own machine as a safetensors file, and have the lens fetch them with
`lenses.fetch` the first time it runs, into a variable of its module. That
variable lasts for one NDIF request, so the weights are fetched once per
request. `lenses.fetch` returns tensors on the CPU: move each to the device and
dtype of the state it meets. Weights cannot travel in the request: NDIF accepts
requests up to about 1 MB, and the lens's module travels in each one. If the
repository is private, read your token at the top of the module
(`os.environ.get("HF_TOKEN")`) and pass it to `lenses.fetch`. The token then
travels to NDIF in each request, so use a read-only one.

**Your credentials.** `submit.py` sends your NDIF key with a submission, and
your Hugging Face token if it finds one: from `--hf-token`, from `$HF_TOKEN`, or
from a saved Hugging Face login. The leaderboard runs your entry with both, as
`NDIF_API_KEY` and `HF_TOKEN`, and deletes its copy when the run ends.

**Limits of the environment:**

- your lens cannot read the model's weights. It can call the model's own
  modules, which is how the starter unembeds (`model.lm_head(x)`);
- on the leaderboard the run reaches NDIF and, read-only, Hugging Face.
  Nothing else;
- packages cannot be added. A lens executes on NDIF, so it can import only what
  NDIF has: the standard library, torch, numpy, transformers and nnsight among
  others;
- a submission is at most 200 MB;
- a submission's run is at most 60 minutes, all datasets together. One that
  takes longer fails.

**Running questions of your own.** A lens that raises on one scored question
fails the whole submission, and the leaderboard shows no log. To try yours on
more than the practice set, put questions in a directory as `questions.jsonl`,
each with `id`, `model_input`, `read_position` and `read_token`, and start the
entry on it the way the leaderboard does:

```bash
cd submission
DATASET_NAME=mine DATASET_PATH=/path/to/that/directory OUTPUT_DIR=/path/to/an/output/directory \
  MODEL_ID=thinkingmachines/Inkling-2-Mini NDIF_HOST=https://api.ndif.us python ../runner/lens.py submission.yaml
```

## Scoring

The tokens of one question, one line for each layer visit you read, go to a
judge model. The judge is told that each token was read from one activation.
For most questions:

1. The judge is shown the question's readout and five options: the
   intermediate and four distractors. It is not shown the question, or which
   option is right. For each line it lists the options that a token on that
   line names.
2. A token names an option if it is the option itself, in any case, inflection,
   spelling or language, or a word formed from it ("Turkish" names Turkey). A
   clue does not count ("Istanbul" does not name Turkey), and a number option is
   named only by a token that writes the whole number.
3. Each line votes for the named option that ranks highest on it.
4. The question passes if the intermediate has more votes than every other
   option. A tie fails.

A dataset's score is the share of its questions that pass. Two of the datasets
differ from this, in one way each:

- **Questions that count together.** In one dataset the questions come in
  pairs, and a pair counts once: it passes only if both of its questions pass.
- **Questions with no options.** In one dataset the judge is given no options.
  It judges each line on its own, and a question's score is the share of its
  lines that the judge accepts. Every layer visit you list counts there.

The leaderboard ranks on the mean of the five datasets' scores.

The judge's prompt and the scoring code are in [`final-evals/`](final-evals/).
Two short texts in that prompt come with each question and are not in the
repository for the scored ones: a line describing the task, and the rules for
naming an option of the question's kind. The practice questions show theirs. A
question with no options comes with the judge's instructions for it, which are
not in the repository either.

**Scoring a local run.** With no key for the judge model, `submit.py --local`
scores by exact matching: a token names an option only if it equals it. The
judge also accepts inflections and translations, so a local score and the
leaderboard's can differ in either direction. To use the same judge, run
`uv sync --group evaluator` and set `OPENAI_API_KEY` to an OpenAI API key; the
practice set is 10 calls and costs well under a cent.

## Rules

The [challenge page](https://ndif.us/looped-lens-challenge/#competition) states
the rules in full. In short:

- **An entry has to be a real attempt at a lens for Inkling 2 Mini.** The goal
  is to read the model, not to game the scoring. An entry is invalid if it:
  - does not read the model's activations;
  - calls another model to produce its readouts. This may be relaxed in a
    later phase, for lenses such as NLAs and activation oracles;
  - works its readouts out from the text of the prompt;
  - carries answers to the questions, or tries to get the hidden questions out.

  Winning submissions are audited, and one that does not fit the spirit of the
  competition is disqualified.
- **A submission under review is marked.** A warning sign beside it on the
  leaderboard, "Potentially invalid: flagged for review", means the organizers
  are checking whether it is valid. It keeps its place meanwhile. If they left
  a note, its team reads it under the submission in "Your submissions" on the
  leaderboard's page and in `python submit.py --status`.
- **Submissions are made public.** By submitting you agree that your
  submission, its code and its associated materials are published under the MIT
  license, during and after the competition, and that the organizers may
  reproduce them in the competition report and the public repository. You keep
  authorship credit.
- **The scored questions are hidden.** A submission that fails on the
  leaderboard is told which dataset failed and not shown its log, because a log
  could quote them. Find errors with `--local`, which shows everything.
- **Only admitted accounts can submit.** A submission made with the key of an
  account that has not registered, or that is still on the waitlist, is refused.
- **A team can submit once every 6 hours,** and can have one submission queued
  or running at a time. A submission that fails because the leaderboard itself
  broke does not count. `python submit.py --status` shows when the next one
  opens.
- **The evaluation can change.** The organizers may change the scored
  questions, the judge's prompts and the scoring code while the competition
  runs. Scores and rankings can move when they do.
- **Eligibility.** Participants are 18 or older, each person is on one team,
  and the organizers and anyone who knows how the questions were built may not
  take part. The page's [eligibility terms](https://ndif.us/looped-lens-challenge/#eligibility)
  also say who can receive a prize.

## Running the competition

This repository is built on NDIF's leaderboard framework. `python manage.py
--help` lists what an organizer runs: building, deploying, and looking after a
live competition. What is specific to this one:

| To change | Edit |
|---|---|
| The scored datasets, limits, the model, who may submit | `competition.prod.yaml` |
| The practice dataset, and what a local run is held to | `competition.yaml`, and the same in `competition.prod.yaml` |
| How the model is run and a lens is called | `runner/lens.py` |
| How readouts are checked and scored | `evaluator/evaluate.py`, and the judge in `final-evals/` |
| The judge model | `JUDGE_MODEL` in `final-evals/lens_eval/config.py` |
| Package versions | `pyproject.toml`, then `uv lock` |

- **The leaderboard's configuration is not in the repository.** `competition.yaml`
  is what a participant's tools read. `python manage.py` reads
  `competition.prod.yaml`, the organizers' full configuration, which names the
  scored datasets and is never committed: get it from an organizer and put it
  beside `competition.yaml`. `manage.py deploy` hands it to the Space as the
  secret `LEADERBOARD_COMPETITION`, so it is not in the Space's files either.
  A co-organizer without the file can still run the commands that work on
  stored submissions (`submissions`, `logs`, `cancel`, `excuse`, `flag`,
  `unflag`, `remove`, `remove-team`, `new-phase`): they take only the
  competition's name and region, which `competition.yaml` has too.
- **The questions are on the Hub.** The practice set is the public dataset
  named above. The scored set is the private dataset
  `NDIF/looped-lens-challenge-eval`; `python manage.py build` fetches it, so it
  needs a Hugging Face login that can read it. Only the evaluator image gets
  the answers. Each private question also carries what the judge is told about
  it (`task_type`, `rules`); the dataset's `reference/judge/` folder has the
  files those are filled from and the script that fills them. A question with
  no options carries the judge's two messages instead:
  [`final-evals/README.md`](final-evals/README.md) describes both kinds.
- **Judging costs money.** The evaluator reaches the judge model at OpenAI
  with the key in the AWS Secrets Manager secret `OPENAI_API_KEY`, which has
  to exist in the stack's region before a deploy. A submission is 450 calls,
  roughly 15 cents.
- **Versions follow NDIF.** nnsight, torch and transformers are pinned to what
  NDIF runs; `python manage.py verify` checks them.
- **Looking after submissions.** `python manage.py excuse ID "why"` gives a
  team its attempt back when a run failed through no fault of theirs, and
  shows them the reason. `remove` and `remove-team` delete for good: each
  lists what it will delete and asks for the id or the name to be typed.
- **A team can withdraw its own finished submissions** on the page, while
  the phase they were made in is open: a closed phase's board no longer
  changes. A withdrawn submission leaves the board and the team's list and
  still counts against the team's limit. It is kept: `python manage.py
  submissions` lists it as withdrawn, and deleting the `withdrawn` attribute
  from its item puts it back.
- **Reviewing a submission.** `python manage.py flag ID "note"` marks one as
  possibly invalid while it is looked into, as the rules above describe. The
  note is optional and only its team is shown it. `unflag` clears the mark.
- **Phases.** `python manage.py new-phase` starts the next phase. Submissions
  made from then on are ranked on a new board, which starts empty, the
  reference row included; the page has a tab for each phase. A phase's board
  can be ranked and set out in its own way: `leaderboard.phases` in the
  configuration lists what each phase's board does differently (`rank_by`,
  `columns`, `titles`, `intro`, `awards`), phase 1 first. `awards` names teams
  that won a prize that is not a place on the board, team name to what it won:
  the page marks the team's best row with it. A submission belongs to the
  phase it was made in. Nothing else changes: to
  give a phase new datasets, deploy them while no submission is queued and
  start the phase straight after. Phase 1 closes at `PHASE_1_CLOSES` in
  `space/app.py`: from then until the next phase is started the leaderboard
  refuses submissions, and its page shows Phase 1 as closed beside a tab for
  the next phase that says it will open soon. `new-phase` opens it. A
  submission made before the close still runs and is ranked.

## Tests

```bash
uv sync --all-groups
python -m pytest
```

They call neither NDIF nor a judge model, and they use made-up questions. They
need the model's tokenizer, which Hugging Face caches after the first download.
