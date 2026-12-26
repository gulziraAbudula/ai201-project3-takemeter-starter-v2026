# TakeMeter

> ### 👋 Start here
>
> **New to this repo? Read [RUNNING.md](RUNNING.md) first** — setup, the
> notebook, the baseline, and what to do when something breaks.
>
> Once `python test.py` passes:
>
> ```bash
> head -5 data/practice_labels.csv     # the shape your labels.csv needs
> ```
>
> Then open `takemeter.ipynb` **in this folder** — in VS Code, or with
> `jupyter notebook` if you prefer. Pick the kernel: the `.venv` inside this
> project. Run section 1, which reports the hardware you'll be training on.
> Everything else waits until you have data.
>
> Nothing to upload, nothing to connect, no accounts and no keys. The notebook
> runs on your machine and writes next to your code.
>
> **The rest of this file is your submission.** Fill it in as you go.

---

<!-- ─────────────────────────────────────────────────────────────────────────
     HOW TO USE THIS FILE

     Unit 5 asks for the first five sections. Unit 6 adds the five below them.

     Everything is pasted as TEXT. No screenshots, no images.

     ⚠️ The confusion matrix especially. The notebook prints one as a markdown
     table, ready to copy. A screenshot of a matrix earns nothing. Paste the
     table.
     ───────────────────────────────────────────────────────────────────────── -->

<!-- ═══════════════════════ UNIT 5 — THE BUILD ═══════════════════════ -->

## What This Does

<!-- Your community, and what your classifier sorts posts into. Three or four
     sentences. -->

TakeMeter classifies NBA discussion from r/nba into four categories: analysis,
fact-telling, reaction, and hot-take. Analysis uses evidence or reasoning to
interpret information; fact-telling mainly reports or quotes it; reaction
expresses a feeling or invites discussion; and hot-take presents speculation or
an unverifiable strong claim. Posts often mix reporting, opinion, and statistics,
so the label depends on the post's main purpose rather than keywords alone.

---

## Label Taxonomy

<!-- Each label: a one-sentence definition and two real examples from your
     reading. Then your decision rule for the hardest boundary.

     The decision rule is worth a point on its own and it's the thing most
     people leave out. Every taxonomy has a hardest boundary. Name yours. -->

### `analysis`

**Definition:** Explains or evaluates NBA information using evidence, statistics,
historical context, or logical reasoning.

**Example 1:** “[OC] I analyzed 1.57 million r/NBA comments to find out who this
sub hates most” — the post explains its dataset and method, then interprets the
results.

**Example 2:** The Lu Dort report adds the Thunder's roster and contract context
to explain why a trade could make sense, rather than only repeating that the
Lakers called.

### `fact-telling`

**Definition:** Primarily reports or quotes information from a source without
adding significant interpretation or opinion.

**Example 1:** Charles Oakley's comments about Patrick Ewing are presented as a
quoted interview, not as the post author's own claim.

**Example 2:** “AJ Dybantsa says he didn't work out for any NBA teams,” followed
by his quote, reports what he said even though the quote itself is a strong
personal claim.

### `reaction`

**Definition:** Expresses personal feelings or invites discussion rather than
primarily reporting facts or analyzing evidence.

**Example 1:** “Jalen Brunson won 7 trophies this year ... What an amazing year
for the Captain Jalen Brunson.”

**Example 2:** “What’s an NBA opinion that would get you ejected from this
thread?” invites a discussion rather than making an evidence-based argument.

### `hot-take`

**Definition:** Presents speculation, predictions, rumors, or strong subjective
claims that cannot yet be verified, even when a source is cited.

**Example 1:** “[Fischer] The Minnesota Timberwolves circled back with the
Milwaukee Bucks this week on Giannis ... asking for even more now than they
were at the deadline.” This is a sourced but unconfirmed trade report.

**Example 2:** “What star players would be worse in today's era?” asks for
counterfactual judgments about how players would perform under different rules.

### The hardest boundary

**Which two labels:** `analysis` and `fact-telling`

**The decision rule I used every time:**
<!-- e.g. "If the post names a specific checkable fact, it's `analysis`, even
     if the tone is heated." -->

If the post mainly repeats what happened or what a source said, I use
`fact-telling`. If it uses evidence or context to interpret why the information
matters, I use `analysis`. A source citation by itself does not make a post
analysis, and a quoted opinion is still fact-telling when the post is simply
reporting the quote.

---

## The Dataset

<!-- Where you collected from, how you labelled, your counts, and three hard
     cases. -->

**Where the posts came from:** Primarily Reddit's r/nba, including posts and
comments. The current `labels.csv` contains 200 labeled rows.

**How I labelled them:** I used ChatGPT (GPT-5.5) to suggest labels for an
initial batch and manually reviewed and corrected every suggestion before using
the final label. The source spreadsheet marks 38 rows
“Yes,” 161 “No,” and one blank for “Pre-labeled by LLM”; those flags were not
carried into `labels.csv`. Based on my confirmation that I labeled them
manually, I marked 20 records as `cold`, choosing five from each class among
rows marked “No” for LLM pre-labeling in the source spreadsheet. Record numbers
below count data rows, not the header: `analysis` 2, 7, 8, 13, 21;
`fact-telling` 3, 4, 5, 11, 12; `reaction` 1, 6, 10, 18, 19; `hot-take` 9, 14,
16, 17, 24.

**Counts per label:**

| Label | Count | Share |
|---|---|---|
| `analysis` | 47 | 23.5% |
| `fact-telling` | 65 | 32.5% |
| `reaction` | 45 | 22.5% |
| `hot-take` | 43 | 21.5% |
| **Total** | **200** | **100%** |

These counts include one duplicate post (rows 129–130), so the file currently
has 199 unique post texts. I need to remove the duplicate and collect a
replacement if I am to keep 200 unique examples.

**Three hard cases**

<!-- Any post that made you pause: what it was, which two labels it could have
     been, and what you chose. These are worth more than the easy 190. -->

**1.**
> *The post:* “Jalen Brunson won 7 trophies this year ... What an amazing year
> for the Captain Jalen Brunson.”
>
> *Could have been:* `analysis` or `reaction`
>
> *I chose, because:* `reaction` — the list supports a celebratory fan response;
> the post does not interpret the achievements or build an evidence-based
> argument.

**2.**
> *The post:* A report says the Lakers called the Thunder about Lu Dort, then
> describes Oklahoma City's roster crunch, player options, and contract context.
>
> *Could have been:* `fact-telling` or `analysis`
>
> *I chose, because:* `analysis` — the added roster and contract context helps
> interpret why a trade might make sense, beyond repeating the reported call.

**3.**
> *The post:* “AJ Dybantsa says he didn't work out for any NBA teams,” followed
> by his statement that teams already know what he can do.
>
> *Could have been:* `fact-telling` or `hot-take`
>
> *I chose, because:* `fact-telling` — the post reports a quote and does not
> adopt the speaker's confident claim as the author's own.

---

## The Training Run

<!-- Your starting model, your settings, and anything you changed and why. -->

**Base model:** The notebook is configured for `distilbert-base-uncased`; I have
not run training yet.

**Settings:** Configured defaults (not yet run): 3 epochs, learning rate
`2e-5`, batch size 16, maximum length 128, seed 42.

**Anything I changed from the defaults, and why:** None so far.

**Split sizes:** <!-- train / val / test, and per-label counts in the test
split. If a label had fewer than about 8 in test, say so — it explains a lot
of next unit's variance. -->

Not generated yet. The notebook plans a 70/15/15 split (about 140/30/30 rows
before removing the duplicate); actual per-label counts will be recorded after
the split is run.

**Before training:** The notebook's current `LABELS` setting lists only
`analysis`, `hot_take`, and `reaction`. It does not match this four-label
dataset, which uses `analysis`, `hot-take`, `reaction`, and `fact-telling`.
That setting must be corrected before training.

---

## How I Used AI

<!-- Two specific moments — what you asked, what came back, what you changed.

     ⚠️ Plus disclosure of any pre-labelling. If you had a model pre-label a
     batch and then read and corrected every one, say that. It's an allowed
     workflow and disclosing it costs you nothing. Not disclosing it is the
     problem. -->

**Moment 1**

- *What I asked for:* Help me stress-test my four definitions by brainstorming
  borderline NBA examples, including posts from forums beyond r/nba.
- *What came back:* Possible label interpretations for quoted opinions,
  statistics, discussion prompts, and counterfactual claims.
- *What I changed:* I treated the examples as feedback on my rules, not as an
  answer key. I clarified that I label a post by its main purpose: reporting a
  quote is fact-telling, evidence-based interpretation is analysis, and an
  unverifiable prediction is a hot-take.

**Moment 2**

- *What I asked for:* Give me candidate labels for an initial batch of Reddit
  posts based on my taxonomy.
- *What came back:* Draft label suggestions that gave me a starting point for
  checking the posts.
- *What I changed:* I read each post and made the final decision using my
  definitions. I reviewed and corrected the suggestions rather than treating
  them as answers to copy.

**Moment 3**

- *What I asked for:* Apply the staff taxonomy to the 30 staff posts and write
  the labels to `my_staff_labels.csv`.
- *What came back:* Draft label suggestions based on the staff rules.
- *What I changed:* I reviewed the labels and made my final calls using the
  staff taxonomy. The agreement result reflects my reviewed judgments.

**Moment 4**

- *What I asked for:* Create 30 synthetic examples for the underperforming
  `reaction` label as a possible training-data improvement.
- *What came back:* 30 AI-written example posts with `reaction` labels.
- *What I changed:* I added them to `labels.csv` and marked each row as
  synthetic. They are generated examples, not collected NBA posts, and I
  should not treat their performance as proof that the model will generalize to
  naturally written reactions.

**Pre-labelling disclosure:** I used ChatGPT (GPT-5.5) to suggest labels for an
initial batch. These were suggestions, not final labels; I reviewed every
suggestion and made the final calls myself. The source spreadsheet records 38
“Yes,” 161 “No,” and one blank, but the final `labels.csv` does not preserve
those per-row flags. I marked 20 manually labeled records as `cold`; these
were selected from rows marked “No” in the source spreadsheet, five per label.

For the Unit 6 synthetic-data improvement, see Moment 4 above.

<!-- ═══════════════════════ UNIT 6 — THE TEST ═══════════════════════

     Don't fill these in during unit 5.
     ═══════════════════════════════════════════════════════════════════ -->

---

## Baseline vs. Trained

<!-- Both models on the same posts. `python baseline.py --trained results.json`
     prints this table for you. -->

| Measure | Baseline | Trained | Difference |
|---|---:|---:|---:|
| Overall accuracy | 0.300 | 0.400 | +0.100 |
| Macro F1 | 0.268 | 0.266 | -0.002 |
| F1 — `analysis` | 0.500 | 0.250 | -0.250 |
| F1 — `fact-telling` | 0.000 | 0.526 | +0.526 |
| F1 — `hot-take` | 0.417 | 0.286 | -0.131 |
| F1 — `reaction` | 0.154 | 0.000 | -0.154 |

Both models were evaluated on the same 30 held-out posts (seed 42).

**What I predicted before I looked:**
<!-- Milestone 1 asks you to write this BEFORE seeing the trained numbers. A
     prediction made afterwards isn't one. -->

My criteria set targets of at least 0.60 accuracy and 0.50 macro F1. I did not
record a separate prediction about whether the trained model would beat the
baseline, so I cannot reconstruct that prediction after seeing the results.

**What the gap actually means:**
<!-- If the baseline matched your trained model, your fine-tuning added
     nothing — and that is a real finding, not a failure. Say it plainly. -->

The trained model got 3 more of the 30 posts right, raising accuracy by 0.10,
but macro F1 was essentially flat and slightly lower. The gain came mainly from
fact-telling F1 improving from 0.000 to 0.526; analysis, hot-take, and reaction
F1 all fell, with reaction at 0.000. So fine-tuning helped accuracy on this
split but did not improve performance consistently across the four labels.
Because this is one small test split, I should treat the result as preliminary.

---

## Run Log — Before

<!-- Five criteria across three seeds. The notebook's section 6 prints the
     spread table; the Target and Verdict columns are yours. -->

| Criterion | Target | Seed 1 | Seed 2 | Seed 3 | Verdict |
|---|---|---|---|---|---|
| 1. Overall accuracy | At least 0.60 in each seed | 0.400 | 0.367 | 0.333 | MISSED |
| 2. Macro F1 | At least 0.50 in each seed | 0.266 | 0.194 | 0.125 | MISSED |
| 3. Per-label F1 | At least 0.35 for every label in each seed | 0.000 (min) | 0.000 (min) | 0.000 (min) | MISSED |
| 4. Accuracy spread | No more than 0.10 across seeds | 0.067 | 0.067 | 0.067 | MET |
| 5. Confidence gap | At least 0.10 in each seed | 0.800 | 0.400 | 0.400 | MET |


### Confusion matrix

<!-- ⚠️ TYPED AS A MARKDOWN TABLE. The notebook prints one ready to paste.
     An image of a matrix earns nothing. -->

| true \ predicted | analysis | hot-take | reaction | fact-telling |
|---|---|---|---|---|
| **analysis** | 1 | 0 | 0 | 6 |
| **hot-take** | 0 | 1 | 0 | 5 |
| **reaction** | 0 | 0 | 0 | 7 |
| **fact-telling** | 0 | 0 | 0 | 10 |

**My biggest off-diagonal number, and what it means:**
<!-- Not "the model made mistakes" — WHICH boundary it didn't learn, and which
     direction. "7 real analysis posts were called hot_take and only 3 went the
     other way" is a direction, not just an error rate. -->
Biggest confusion: 7 real `reaction` posts called `fact-telling`.
The other direction: 0 real `fact-telling` posts called `reaction`.

That's lopsided — the model leans toward `fact-telling` on this pair.
A direction like that usually points at your labelling rather than the
model. Your agreement report is the thing that can tell you which.


---

## Verdicts and Diagnoses

<!-- MET or MISSED against LAST UNIT's target. The target has to hold across
     all three seeds, not turn up sometimes. -->

| # | Criterion | Target | Verdict | How I decided |
|---|---|---|---|---|
| 1 | Overall accuracy | At least 0.60 in each seed | MISSED | The three accuracies were 0.400, 0.367, and 0.333, so none reached 0.60. |
| 2 | Macro F1 | At least 0.50 in each seed | MISSED | Macro F1 was 0.266, 0.194, and 0.125, so none reached 0.50. |
| 3 | F1 for each label | At least 0.35 for every label in each seed | MISSED | At least one label fell below 0.35 in every seed; in seed 2024, `analysis`, `hot-take`, and `reaction` all scored 0.000. |
| 4 | Accuracy consistency | Accuracy spread no more than 0.10 | MET | Accuracy ranged from 0.333 to 0.400, giving a spread of 0.067. |
| 5 | Confidence calibration | At least 0.10 gap between the most- and least-confident thirds in each seed | MET | The confidence gaps were 0.800, 0.400, and 0.400 in seeds 42, 7, and 2024, all above 0.10. |

**Diagnoses**

<!-- For each miss: the cause, and how you know. The four common causes are:
     too few examples for a label, a boundary you applied inconsistently, a
     genuinely hard label pair, and a task the model can't reach from this
     much data.

     ⚠️ Use your agreement report as evidence. It is the only instrument you
     have that can tell a LABELLING problem from a MODEL problem, and this
     section is graded on whether you used it that way. -->
- **Criterion 1 — overall accuracy: missed. Cause: too few examples and too little
  data to learn all four boundaries reliably.** Accuracy was 0.400, 0.367, and
  0.333, all below the 0.60 target. With only 200 posts in the training set and
  about 30 posts in each test split, each run is sensitive to a few
  predictions. The model also repeatedly defaults to `fact-telling`: it was
  predicted for all 10 true `fact-telling` posts and for nearly every miss,
  including 7/7 true `reaction` posts in seed 42 and all 7 true `analysis`
  posts in seeds 7 and 2024. That is a model/data limitation, not evidence that
  accuracy failed for one reason only.

- **Criterion 2 — macro F1: missed. Cause: too few examples for the harder labels
  and weakly learned label boundaries.** Macro F1 fell from 0.266 to 0.194 to
  0.125 across the three seeds, far below 0.50. `fact-telling` remained relatively
  stable at 0.526, 0.526, and 0.500, while `analysis`, `hot-take`, and
  `reaction` had F1 values of 0.250/0.000/0.000, 0.286/0.000/0.000, and
  0.000/0.250/0.000. This instability is consistent with only 43–65 examples per
  label overall and 6–10 test examples per label. The agreement report does not
  point to a widespread labeling problem: I agreed with staff on 29 of 30 posts.
  My sole disagreement was staff `hot-take` versus my `analysis`, so the
  available evidence is too sparse to claim that broad labeling inconsistency
  caused this miss.

- **Criterion 3 — per-label F1: missed. Cause: weak label boundaries for
  `reaction`, `analysis`, and `hot-take`, with too few examples to stabilize
  them.** In every seed at least one label scored below 0.35; in the worst seed,
  every non-`fact-telling` label scored 0.000. The most visible boundary problem
  was `reaction` versus `fact-telling`: seed 42 classified all 7 true
  `reaction` posts as `fact-telling`, with no true `fact-telling` post classified
  as `reaction`. My agreement report had only one disagreement, staff
  `hot-take` versus mine `analysis`, so it does not directly confirm repeated
  inconsistency on the `reaction` boundary. Together, the sparse agreement
  evidence and the seed-to-seed collapses suggest that the model cannot learn
  these boundaries reliably from 200 examples, rather than a demonstrated
  mismatch in my own labels.


---

## Agreement Report

<!-- Your rate against the staff set, and every disagreement adjudicated.

     Remember you labelled these 30 under the STAFF taxonomy in
     data/staff_taxonomy.md, not your own — so every argument below is made
     from those definitions and those decision rules. -->

**Important:** The agreement result below measures my reviewed judgments in
`my_staff_labels.csv` against the staff labels.

**Agreement rate:** 29 / 30 = 96.7%

<!-- Nobody grades this number. A 60% who argues every disagreement from the
     stated rules beats a 95% who wrote "staff was right" nine times. Several
     of the 30 were chosen because they're genuinely ambiguous — you should be
     winning some of these. -->

**Disagreements**

<!-- Three lines each: the post, both labels, and who you think is right and
     why — grounded in the staff definitions you were both applying.

     Then sort each into one of three piles:
       (a) the rule covered it and I applied it loosely → a consistency problem
       (b) the rule genuinely doesn't say               → a gap in the definitions
       (c) the rule is ambiguous here and my reading is defensible → argue it.
           This is a legitimate win.

     Pile (a) is the one that matters most for your diagnosis: if you applied a
     written rule two different ways on 30 posts, that is direct evidence about
     what you did across your own 200. -->

**1.**
> *The post:*
>
> “Times are down about 3% since the shoe rules changed, so obviously the shoes
> are the whole story and the sport has a problem.”
>
> *Staff said hot-take / I said analysis.*
>
> *My call, and why:*
>
> Staff is right. The 3% change and shoe-rule timing are specific facts, but
> neither fact carries the argument. The post jumps directly to “obviously the
> shoes are the whole story” and makes a confident general claim about sports
> and shoes. That matches the staff rule that a statistic used as decoration
> makes the post `hot_take`, not `analysis`.
>
> *Which pile:* (a) — I applied the `analysis` vs `hot_take` rule loosely by
> treating the presence of a checkable number as enough, even though the number
> was not load-bearing.

**What the pattern in my disagreements tells me:**

There was one disagreement in the staff-set draft, on the boundary between
`analysis` and `hot_take`. It does not provide enough evidence to identify a
general labeling problem across all 200 posts, but it is direct evidence that I
need to check whether the claimed fact actually supports the conclusion rather
than merely appearing beside it.


---

## The Improvement

**What I changed:**

I added 30 synthetic examples to the `reaction` label, increasing it from 45
to 75 examples and the dataset from 200 to 230 rows. I did not change existing
labels or manually place examples in the test set. The notebook split the
expanded dataset at random, so some synthetic examples are in the test sets.
The new rows are tagged as synthetic in the CSV notes; they are generated
examples, not collected posts.

**Which diagnosis pointed at it:**

The `reaction` F1 scores were 0.000, 0.250, and 0.000 across the three seeds.
In seed 42, all seven actual `reaction` posts were predicted as `fact-telling`.
Adding reaction examples directly targets that weak label and its confusion
with `fact-telling`. The agreement report's single `analysis`/`hot-take`
disagreement is separate evidence about another boundary; it did not motivate
this improvement.

### Run Log — After

| Criterion | Target | Seed 42 | Seed 7 | Seed 2024 | Verdict |
|---|---|---|---|---|---|
| 1. Overall accuracy | At least 0.60 in each seed | 0.486 | 0.486 | 0.486 | MISSED |
| 2. Macro F1 | At least 0.50 in each seed | 0.355 | 0.310 | 0.310 | MISSED |
| 3. F1 for every label | At least 0.35 for every label in each seed | 0.000 (`hot-take`) | 0.000 (`analysis`, `hot-take`) | 0.000 (`analysis`, `hot-take`) | MISSED |
| 4. Accuracy consistency | Spread no more than 0.10 | 0.486 | 0.486 | 0.486 (spread 0.000) | MET |
| 5. Confidence gap | At least 0.10 in each seed | 0.636 | 0.545 | 0.091 | MISSED |

**Did it help, and how do I know:**

<!-- Report what changed, and say plainly if the improvement did not help. -->

On the recorded runs, the added reaction examples coincide with a clear
increase in `reaction` F1: from 0.000/0.250/0.000 before to
0.609/0.696/0.667 after. Accuracy rose from 0.400/0.367/0.333 to 0.486 in
each seed, and macro F1 rose from 0.266/0.194/0.125 to 0.355/0.310/0.310.
However, accuracy, macro F1, and per-label F1 still missed their targets, and
the confidence-gap target was missed in seed 2024. This is suggestive, not a
clean causal comparison: the test sets changed from 30 to 35 posts and contain
2, 5, and 2 synthetic examples in seeds 42, 7, and 2024. Also, the original
dataset has one duplicate post that landed in both training and test for seed
7, creating a leakage risk. These results do not establish performance on newly
collected real posts; the duplicate should be resolved and the run repeated
before drawing a firm conclusion.


---

## What's Still Broken

<!-- For each criterion still missed: what you'd do, and why you stopped. -->

Accuracy (0.486 in all seeds) and macro F1 (0.310–0.355) remain below target.
The per-label criterion is still missed because `analysis` F1 is 0.250/0.000/0.000
and `hot-take` F1 is 0.000 in all three seeds. The confidence gap is only 0.091
in seed 2024. The seed 7 train/test duplicate also needs to be removed before
relying on the after-run metrics. The confusion matrices show the model still
struggles with `analysis` and `hot-take`; I would next collect and manually
review authentic examples for those boundaries, but stopped after this one
improvement so the experiment would not mix multiple changes.


**The gap between what I meant my labels to capture and what the model
learned:**
<!-- Two sentences. Your confusion matrix is the evidence. -->

I distinguish evidence-based analysis from unsupported hot takes, personal
reactions, and straightforward factual reporting. The after-run confusion
matrices show `reaction` F1 improving, but `analysis` and `hot-take` remain
frequently predicted as other labels, so the model has not reliably learned
those distinctions from this small dataset.



<!-- ═════════════════════════════════════════════════════════════════════

     SUBMISSION CHECKLIST — unit 5

       [ ] criteria.md has five numbered criteria, each naming a NUMBER
       [ ] Each has a reason underneath tied to your data or taxonomy
       [ ] labels.csv: at least 150 rows, text/label/note, ONE file not split
       [ ] No label above 70%
       [ ] All five unit 5 sections have real content
       [ ] Label Taxonomy includes the decision rule for your hardest boundary
       [ ] The Dataset includes three hard cases
       [ ] results.json and test_split.csv committed (the notebook does this)
       [ ] At least four new commits
       [ ] Repository URL submitted — WRITE IT DOWN

     SUBMISSION CHECKLIST — unit 6

       [ ] Baseline vs. Trained table, with your prediction written beforehand
       [ ] Run Log — Before, five criteria across three seeds
       [ ] Confusion matrix TYPED AS A MARKDOWN TABLE
       [ ] A verdict on every criterion
       [ ] A diagnosis for every miss, using the agreement report as evidence
       [ ] Agreement Report with every disagreement adjudicated
       [ ] One improvement, with Run Log — After
       [ ] What's Still Broken
       [ ] results_three_seeds_before.json, results_three_seeds_after.json,
           baseline_results.json and
           agreement_results.json committed
       [ ] At least four new commits
       [ ] The SAME repository URL as last unit

     Do not delete and recreate this repository.
     ═════════════════════════════════════════════════════════════════════ -->

---

📖 **How to run this project: [RUNNING.md](RUNNING.md)**
