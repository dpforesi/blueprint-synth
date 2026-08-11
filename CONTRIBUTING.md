# Contributing to blueprint-synth

Thanks for looking. This is a small library with a specific job, so a little context up front
saves a lot of review churn.

## Setup

```bash
git clone https://github.com/dpforesi/blueprint-synth
cd blueprint-synth
python -m venv .venv && source .venv/bin/activate
pip install -e . pytest
pytest
```

The suite is fast (a couple of seconds). Please run it before opening a PR.

## Three names, one project

- The **PyPI distribution** is `blueprint-synth` — `pip install blueprint-synth`
- The **import name** is `blueprint` — `from blueprint import Blueprint, Feature, Class, Influence`
- Some older internal docs still say "Blueprint" or "DataSmythe"; those predate the rename.

## What this project cares about most

**Silent wrong data is the worst possible failure.** A blueprint that raises is an inconvenience.
A blueprint that returns a plausible-looking DataFrame with a broken relationship in it can end
up in someone's model, test suite, or demo without anyone noticing. Bugs of that shape are the
top priority, and they are labelled [`silent-data`](https://github.com/dpforesi/blueprint-synth/labels/silent-data).

When you add a parameter, ask what happens if a user misspells it or passes something out of
range. Raising is almost always better than continuing.

**Reproducibility is a contract.** The same blueprint and the same `seed` must produce the same
frame, forever. Two consequences for contributors:

- Never draw from a bare `np.random.*` — thread the `Generator` through, or derive a sub-seed the
  way `_class_feature_seed` and `_influence_edge_seed` do.
- If a change alters the values an existing blueprint emits, say so explicitly in the PR. That is
  sometimes the right call, but it is never a silent one.

**The packaged Agent Skill is part of the public API.** `blueprint/skill/SKILL.md` and
`blueprint/skill/references/gotchas.md` ship in the wheel and teach coding agents how to use the
library. If your change makes anything in there wrong, update it in the same PR.

## Tests

`tests/` mirrors the package layout. New behaviour needs a test; a bug fix needs a regression
test that fails before the fix.

For anything touching generation, assert on **values at a fixed seed**, not just on shape or
dtype — that is what catches an accidental change to the reproducibility contract.

## Where to start

Issues labelled [`good first issue`](https://github.com/dpforesi/blueprint-synth/labels/good%20first%20issue)
are self-contained and have a reproduction in the body. The
[`silent-data`](https://github.com/dpforesi/blueprint-synth/labels/silent-data) label is the
highest-value backlog. Larger planned capabilities live in [ROADMAP.md](ROADMAP.md) — please
comment on the tracking issue before starting one of those, so we can agree on the shape first.

## Style

Match the surrounding code. No formatter is enforced; the codebase is plain, un-decorated Python
with type hints on signatures and very few comments. Comments explain *why*, not *what*.
