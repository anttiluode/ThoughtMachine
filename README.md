# ThoughtMachine

A frozen Qwen3-1.7B that works through a task one step at a time, in your browser. You can watch every step, and
every forward pass is counted.

A **step** is one operation the model is taught in context and that is named by a made-up word: zorp = opposite,
blick = capital, vurn = female, vlorb = past, plim = young, drask = kind, plunk = next. The model sees five
examples, then `Word: <x>\n<cue>:`. The first step reads the start word. Every later step gets the previous
step's result through one of three **hand-offs**:

| route | what the next step receives | cost |
|---|---|---|
| **verbal** | the previous answer, finished into a whole word and read again as text | 1 pass + the passes needed to finish the word |
| **snap** | the previous top token's own state, written into a neutral slot after block 8 | 1 pass |
| **soft** | the probability-weighted mixture of the top-4 tokens' slot states | 1 pass |

These routes come from [ComputationalPathAtlas](https://github.com/anttiluode/ComputationalPathAtlas). There,
snap did best on the sequences used to fit the maps, soft 4 on held-out sequences, and plain text on two of the
compositions. The top token's probability (p1) was the only signal that predicted, before the next step ran,
whether that step would go right (AUC ≈ 0.73). So the machine can choose the route per hand-off:

- **adaptive**: snap when p1 ≥ hi, soft when lo ≤ p1 < hi, verbal when p1 < lo.
- **adaptive + check**: the same rule, plus a check. If a written hand-off (snap or soft) leaves the next step
  with p1 < floor, that step is run again from the spoken word, and the more confident of the two results is
  kept. The extra passes are counted.

You can watch each step block by block through the **logit lens**: at every block, what the model would say if
it had to answer there. The **commit block** is the first block after which that answer never changes. The atlas
found operations living in blocks 17–19 and ending at 20, the same place the J-space explorations saw the turn
toward the motor side. The page tints that window, so you can see where each step's answer settles.

## Run it

```
pip install -r requirements.txt
python serve.py            # loads Qwen3-1.7B (float32, ~7 GB of VRAM), then open http://localhost:8765
python duel.py             # the measured comparison; writes runs/<time>/duel.json and duel.html
python creature.py --days 8  # the sleeping creature, headless, against fixed habits; writes runs/<time>_creature/
python -m unittest test_tm # plumbing tests on a random tiny model
```

`serve.py` also serves the creature's world at http://localhost:8765/creature.

`--tiny` on either script runs a random tiny model, which only tests the plumbing.

If Hugging Face downloads fill your C: drive, set `setx HF_HOME "D:\hf_cache"` once and open a new terminal.

### The live page (serve.py)

- **Think**: pick a start word and a program (the presets include Monday → next ×4, bull → female → young,
  buy → opposite → past, France → capital → kind, and held-out sequences such as summer and Mars). Pick a
  hand-off and watch the steps arrive. Each step shows its top answers, p1, entropy, the logit-lens strip over
  all 28 blocks with the commit block outlined, and whether it is right according to the data. Between steps
  you see which route was taken, why, and exactly what was written (the word, or the mixture with its weights).
  The examples each step was shown are in a fold-out.
- **Compare**: the same start, program and examples, run every way at once: final answer, p1, passes, the path
  taken, and the hand-offs used.
- **Duel**: the latest `duel.py` report. Once a duel has run, its chosen thresholds become the sliders' defaults.

### The duel (duel.py)

Every way of working through a task runs on the same tasks with the same examples:

- **verbal / snap / soft**: one route for every hand-off.
- **adaptive** and **adaptive + check**: thresholds chosen on the **fit sequences only** (days, months,
  numbers, ordinals), over a small grid.
- **think aloud**: one context, with each answer written out (`Word: Monday\nplunk: Tuesday\nplunk:`).
- **one pass**: a single prompt and a single forward pass (`Start: Monday\nSteps: 3\nAnswer:` with four worked
  examples), either from the same sequence (generous) or from other sequences (the same knowledge the chains
  get). For compositions, four other items of the same composition under a new made-up word.

The verdict is on **held-out sequences** (seasons, letters, planets, notes) and on five **compositions**
(opposite twice, young of female, past of opposite, opposite of past, kind of capital). Neither is used to choose
anything. The report gives, for each way:

- accuracy at the end and by number of steps
- forward passes per task
- which hand-offs the adaptive ways actually used
- how many checks found something better

A new question: does the commit block predict whether a step goes right (this step and the next one) better than
p1 does? Answering it means comparing the AUCs, and the mean commit block when right versus when wrong.

The latent routes draw on a lexicon: each word's slot state, computed once (one pass per new word) and shared by
every way. The lexicon passes are reported separately, not hidden.

## Files

- `machine.py`: the machine (frames, the batched forward pass with slot writes and the logit lens, the lexicon,
  word finishing, the chain with routing and checks, think-aloud, one-pass).
- `duel.py`: the measured comparison.
- `creature.py`: the sleeping creature (the habit table, day, night, the headless experiment).
- `page.py`: the duel as a self-contained HTML page.
- `serve.py` and `web/`: the live pages (`/`, `/creature`) (standard library HTTP server, server-sent events, no build step).
- `lm.py` and `data.py`: shared with the earlier repos.
- `test_tm.py`: plumbing tests.

## Results

### First duel: run `20261218-111855` (Qwen3-1.7B, 17 min)

**Fit sequences** (days, months, numbers, ordinals; the thresholds were chosen here). Columns k=1 to k=6 give
accuracy after that many steps.

| way | right at the end | passes / task | k=1 | k=3 | k=6 |
|---|---|---|---|---|---|
| verbal | 0.68 | 5.94 | .83 | .62 | .64 |
| **snap** | **0.77** | **3.45** | .83 | .62 | **.95** |
| soft | 0.72 | 3.45 | .83 | .71 | .68 |
| adaptive (hi .5, lo .3) | 0.75 | 3.59 | .83 | .71 | .82 |
| adaptive + check (hi .5, lo 0, floor .4) | 0.76 | 4.12 | .83 | .71 | .77 |
| think aloud | 0.73 | 6.93 | .83 | .62 | .73 |
| one pass, same-sequence examples | 0.68 | 1 | .71 | .75 | .64 |
| one pass, other examples | 0.35 | 1 | .58 | .29 | .32 |

**Held-out sequences** (seasons, letters, planets, notes).

| way | right at the end | passes / task | k=1 | k=3 | k=6 |
|---|---|---|---|---|---|
| verbal | 0.34 | 5.77 | .59 | .33 | .17 |
| snap | 0.31 | 3.38 | .59 | .33 | .11 |
| soft | 0.33 | 3.38 | .59 | .33 | .17 |
| adaptive | 0.34 | 3.87 | .59 | .38 | .17 |
| adaptive + check | 0.34 | 4.69 | .59 | .38 | .22 |
| **think aloud** | **0.40** | 6.80 | .59 | .38 | **.39** |
| one pass, same-sequence examples | 0.20 | 1 | .36 | .10 | .17 |
| one pass, other examples | 0.09 | 1 | .27 | .05 | .00 |

**Compositions** (accuracy at the end, passes per task in brackets).

| way | opposite twice | young of female | past of opposite | opposite of past | kind of capital |
|---|---|---|---|---|---|
| verbal | .78 (3.0) | **.70** (3.2) | **.85** (3.0) | **.80** (3.0) | **.91** (3.3) |
| snap | .82 (2.0) | .60 (2.0) | .80 (2.0) | .65 (2.0) | .68 (2.0) |
| soft | .82 (2.0) | .50 (2.0) | .80 (2.0) | .70 (2.0) | .68 (2.0) |
| adaptive | .82 (2.0) | .60 (2.1) | .80 (2.0) | .65 (2.0) | .68 (2.0) |
| adaptive + check | .82 (2.1) | .60 (2.8) | .80 (2.0) | **.80** (2.6) | .77 (2.4) |
| think aloud | .03 | .70 | .10 | .15 | .00 |
| one pass, other examples | 1.00 | .70 | .40 | .55 | .98 |

**What predicts whether a step goes right** (AUC; held-out sequences and compositions pooled; about 549 steps and
290 step pairs per way).

| way | this step: p1 | this step: early commit | next step: p1 | next step: early commit | commit block, right / wrong |
|---|---|---|---|---|---|
| verbal | .73 | .65 | .63 | .56 | 23.1 / 24.2 |
| snap | .76 | .67 | .70 | .66 | 22.9 / 24.3 |
| soft | .76 | .68 | .71 | .66 | 22.9 / 24.4 |
| adaptive | .75 | .69 | .67 | .64 | 22.9 / 24.4 |
| adaptive + check | .74 | .65 | .67 | .61 | 22.9 / 24.1 |

### Third duel: run `20261218-122627` (v2: aware routing, latent lists, mixed programs; 28.6 min)

The thresholds chosen on fit sequences were hi = 0 for every router, so the routers came out as:
- **adaptive:** always snap.
- **aware:** speak where the operation changes, snap otherwise.

**Mixed programs** (150; random start, 2–4 operations, about 30% of hand-offs change operation; never used for
choosing):

| way | right at the end | passes / task | 2 ops | 3 ops | 4 ops |
|---|---|---|---|---|---|
| verbal | 0.680 | 4.41 | .82 | .50 | .56 |
| snap | 0.633 | 2.65 | .71 | .59 | .48 |
| soft | 0.673 | **2.65** | .71 | **.68** | .56 |
| **aware + check** | **0.687** | 3.36 | .81 | .59 | .48 |
| aware | 0.673 | 3.20 | .81 | .55 | .48 |
| think aloud (restated) | 0.653 | 5.46 | .72 | .59 | .56 |
| latent restated (soft) | 0.500 | 2.65 | .63 | .43 | .22 |
| latent list (snap / soft) | 0.120 / 0.147 | 2.65 | | | |

**Compositions:** aware gets exactly verbal's scores (.78→.82, .70, .85, .80, .91; mean .82) at 2.9 passes
instead of 3.1. On opposite twice it snaps, because that hand-off does not change operation, and scores .82
against verbal's .78.

**Held-out sequences:** latent restated (soft) gets 0.361 at 3.38 passes, against 0.344 for verbal at 5.77 and
0.459 for spoken restated think-aloud at 6.79.

**What this says:**
1. **Speaking at gear shifts and staying silent in grooves loses nothing against always speaking, and costs about
   a quarter fewer passes.** On mixed programs: 0.687 against 0.680 at 3.36 against 4.41 passes. On
   compositions: the same scores at 2.9 against 3.1. The accuracy difference is one task in 150, so the claim is
   "as good, cheaper", not "better".
2. **Soft is nearly as good as verbal on mixed programs at 40% fewer passes** (0.673 against 0.680, one task
   apart). On 3-operation programs it is the best way (0.68 against 0.50 for verbal; n is small).
3. **History written into slots only works when restated, and breaks when operations mix.** The latent list
   collapses (0.12–0.15 on programs). Latent restated is the cheapest way that beats verbal on held-out sequences,
   but it falls to 0.50 on mixed programs. That is the same interference between examples seen in spoken
   think-aloud. One shared context holding several operations' examples hurts. Separate frames do not have the
   problem.
4. **The logit lens names the operation inside the operation window.** On buy → opposite, the lens at **block
   17** says **相反** (Chinese for "opposite"), block 18 "reverse" in one trace, then "buy/bought" at 21 and
   "sell" from 22. On winter → next, blocks 21–22 say **秋天** ("autumn") before English "autumn" at 23. In
   these traces the operation itself appears as a word in block 17, inside the 17–19 window the atlas found,
   before the English answer settles after the turn at 20. That is shown in a handful of traces, not counted
   over all of them.
5. **Signals are unchanged.** p1 predicts the step's own correctness with AUC 0.73–0.77 and the next step's with
   0.63–0.71. Early commit is lower (0.65–0.68 and 0.56–0.66). Right answers commit about 1.2 blocks earlier
   (about 22.9 against 24.3).

Cost note: 1113 shared lexicon lookups (one pass per new word state) are not included in the per-task passes.
Forward passes also differ in length.

### Second duel: run `20261218-120336` (code from just before v2: the two fixes, not yet aware/latent/programs)

| way | fit sequences | held-out sequences | passes / task (held-out) |
|---|---|---|---|
| verbal | 0.68 | 0.34 | 5.77 |
| snap | 0.77 | 0.31 | 3.38 |
| adaptive (the grid chose hi = 0, i.e. always snap) | 0.77 | 0.31 | 3.38 |
| adaptive + check | 0.77 | 0.32 | 3.80 |
| think aloud (list) | 0.73 | 0.40 | 6.80 |
| **think aloud (restated)** | **0.84** | **0.46** | 6.79 |

Compositions with restated think-aloud: opposite twice .85, young of female .50, past of opposite .25, opposite of
past .10, kind of capital .96.

- Once always-snap was in the grid, the calibration chose it. **A router that uses only p1 adds nothing over
  always snapping.**
- **Restated think-aloud is the most accurate way so far** (fit .84, held-out .46, k=5 held-out .53), at about
  twice the passes of snap. The whole history, spoken and restated, is the strongest form of working memory
  measured here.
- **The restated format fixed kind of capital (0.00 → 0.96) but not the verb compositions** (past of opposite
  .25, opposite of past .10). There, step 1 already goes wrong when examples of two operations share one context
  (buy → "bought"). Separate frames per step (the chains) do not have that problem. So that is interference
  between examples, not a format problem.
- The aware router, latent lists and mixed programs are in the third duel above.

### What the first duel says

1. **On the sequences used for fitting, the written latent hand-off beats speaking, at lower cost.** Always-snap
   gets 0.77 with 3.45 passes, against 0.68 with 5.94 for verbal. At six steps it is 0.95 against 0.64. Writing
   the top token's own state back into the slot loses less than finishing the word and reading it again does.
2. **Adaptive routing did not beat the best single route anywhere.** On the fit sequences it scored 0.75–0.76,
   against 0.77 for always-snap. The grid did not include "always snap" (the lowest snap threshold was 0.5), so
   the calibration could not have chosen it. That is fixed now: the grid includes hi = 0. On held-out sequences
   every chained way lands at 0.31–0.34. The check fired 80 times and kept the spoken redo 62 times, but final
   accuracy did not move.
3. **Which route wins depends on the kind of operation, and p1 does not see it.** On sequences (one operation
   repeated) snap is best. On compositions of two different relations, verbal is best on 4 of 5 (kind of capital
   0.91 vs 0.68, opposite of past 0.80 vs 0.65), at about 1.5× the passes. The check recovers part of that
   (opposite of past 0.80, kind of capital 0.77) at 2.4–2.6 passes. The router decides from confidence, but the
   thing that matters here is the change of operation. A router needs to know about that change, not only about
   confidence.
4. **Held-out sequences are limited by step 1.** Every chained way starts at 0.59 at k=1, because the model does
   not apply "plunk" to letters, planets and notes reliably from other sequences' examples. The hand-off cannot fix
   that. Think aloud (a growing list in one context) degrades least over steps: 0.39 at k=6 against 0.11–0.22.
   The list gives later steps the whole run so far, which a single-slot hand-off does not carry.
5. **The commit block carries information, but less than p1.** Early commit predicts the step's own correctness
   with AUC 0.65–0.69, against 0.73–0.76 for p1. The answers settle late: around block 23 when right and around
   block 24 when wrong. That is after the 17–19 operation window and after the turn at 20. So the operation is
   done in 17–19, and the word is fixed only a few blocks later. It has not been tested yet whether commit adds
   anything on top of p1.

### Confounds found in this run (fixed in the code, need a rerun)

- **Think aloud on compositions (0.00–0.15) is a format failure, not a result.** In
  `Word: France\nblick: Paris\ndrask:` the second cue is read as applying to France, so it answers "country". The
  live compare shows the same thing: buy → "bought", go → "went". A **restated** variant now exists
  (`...blick: Paris\n\nWord: Paris\ndrask:`), and both variants are reported.
- **One pass on opposite twice (1.00) and kind of capital (0.98) is copying, not computing.** Every example of
  opposite twice maps a word to itself, and every example of kind of capital answers "city", so the prompt can be
  solved without doing either operation. Those two columns say nothing about one-pass ability.
- The adaptive grid now includes always-snap (hi = 0).

## v2: two new ways, from the first duel

**Aware routing.** The first duel showed that the best route depends on whether the operation changes. Snap wins
while the same operation repeats, and the spoken word wins when the operation switches (capital → kind). The
**aware** router uses exactly that: verbal when the operation changes; while it repeats, snap when p1 ≥ hi and
soft otherwise. **Aware + check** adds the check.

**Latent think-aloud.** Thinking aloud degraded least over many steps because the whole list stays in the
context. The latent list keeps that list, but never speaks the answers. Each answer is written as a state (snap
or soft) into a neutral slot where its word would have stood:
`Word: Monday / plunk: [s1] / plunk: [s2] / plunk:`. That costs one pass per step and carries the history.
**Latent restated** uses `plunk: [s1] / Word: [s1] / plunk:`, the format that does not misread compositions.

**Mixed programs.** A random start word followed by 2–4 operations, leaning toward changing the operation. Two
new operations make that possible:
- **season** (frell): January → winter.
- **rank** (gorm): three → third.

So programs like `March → season → next → next` (spring, summer, autumn) and `two → next → rank → next` (three,
third, fourth) exist. Capitals are kind "city" in the answer key. That is never shown as an example, so
`France → capital → kind` stays as it was. Mixed programs are scored in the duel and are never used to choose
anything.

## The sleeping creature (creature.py, /creature)

A Thought Machine that learns its own thinking habits while it sleeps.

**Day.** The creature meets stones. Each stone carries a start word and a mixed program. To eat it has to think
the program through: a right answer is food (1), and every forward pass costs energy (0.1 by default). At each
hand-off it picks a route from its **habit table**, keyed by three things:
- whether the operation changes
- which operation comes next
- how sure the last step was (sure ≥ 0.7, torn ≥ 0.3, lost)

A key with no habit yet falls back to the p1 rule.

**Night.** It replays the day. Every hand-off of every stone is dreamt three times, with snap, soft and verbal
forced at that hand-off and the creature's habits everywhere else. These are real forward passes on the same
examples, at no daytime cost. Each dream's score is credited to (that hand-off's key, that route). A key's habit
becomes the route with the best mean score once each route has been dreamt there at least three times.
**Only routing is consolidated; the weights never change.**

**The measure.** Every day brings new stones: new words, new programs, new examples. Fixed habits are scored on
the same stones: always snap, always verbal, the p1 rule, and aware. If sleep teaches something that carries
over, the creature's daily score rises above its own day-1 level and toward or past the best fixed habit.

**In the browser:**
- The creature walks to each stone, thinks in a bubble (every step, with the route as a colored dot), and eats
  or doesn't.
- At night it curls up, and the dream bubble shows each replayed hand-off with all three outcomes.
- The habit table lights up where a habit changed.
- The day curve plots the creature against the fixed habits.
- Click any stone in the log to see the full trace with the logit lens.
- The creature's state is kept in `runs/creature_live.json` between runs. "Reset creature" starts over.

Not run yet on the real model; tested only on the tiny random model.

## Next

- Rerun the duel. It now includes the restated think-aloud, aware routing, latent lists, mixed programs and
  always-snap in the grid.
- Run `creature.py --days 8`: does sleep beat the best fixed habit on new stones?
- Consolidating into the weights: once a habit is stable, compile it (ReusableThoughtCompiler style), so the
  routing it chose stops needing a choice.
