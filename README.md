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
python -m unittest test_tm # plumbing tests on a random tiny model
```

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
- `page.py`: the duel as a self-contained HTML page.
- `serve.py` and `web/`: the live page (standard library HTTP server, server-sent events, no build step).
- `lm.py` and `data.py`: shared with the earlier repos.
- `test_tm.py`: plumbing tests.

## Results

Not run yet on the real model. Everything has only been tested on the tiny random model.

## Next

**Option B, the sleeping creature:** an HTML world with a creature whose actions are steps. While awake it uses
the router. While it sleeps it replays the day's traces and consolidates which route worked where (routing first,
weights later).
