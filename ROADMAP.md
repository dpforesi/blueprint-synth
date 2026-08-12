# Roadmap

Where blueprint-synth is going. Bugs and smaller API work are tracked as
[issues](https://github.com/dpforesi/blueprint-synth/issues); this file is for the larger
capabilities — the ones that change what the library can express, not how pleasant it is to use.

Nothing here is committed to a date. Items are ordered by leverage: each tier assumes the one
above it. Each has a tracking issue labelled [`epic`](https://github.com/dpforesi/blueprint-synth/labels/epic);
comment there before starting one.

The differentiator is the **declarative causal graph** — you say *why* one column moves another,
and the generated data preserves it. Everything below is meant to remove reasons to pick another
tool *despite* preferring that model. Nothing below should dilute it.

---

## Now — correctness and trust

Before new capability: the emit pipeline has behaviours that produce plausible-looking but wrong
data, and they are the first thing a new user hits. These are filed individually under
[`silent-data`](https://github.com/dpforesi/blueprint-synth/labels/silent-data) and
[`correctness`](https://github.com/dpforesi/blueprint-synth/labels/correctness). Headline items:

- [ ] Unknown `Feature` kwargs are silently ignored, so a typo yields an all-zero column
- [ ] Constructor `clip=` does not hold after influences run
- [ ] `computed` columns are evaluated in declaration order rather than dependency order
- [ ] Column values shift when features are reordered, because generation shares one RNG
- [ ] `emit()` never calls `validate()`, so undefined references surface as a bare `KeyError`

## Tier 1 — table stakes

- [ ] **Distributions beyond Gaussian.**
  Every numeric column is currently `normal(base, std)`. Real data is lognormal (income, price,
  session length), Pareto (spend, follower counts), exponential (inter-arrival times), beta
  (rates), Poisson or negative-binomial (counts), or multimodal. Add
  `dist="lognormal" | "pareto" | "exponential" | "beta" | "gamma" | "poisson" | "zipf"`, plus
  `dist="mixture"` and `dist="empirical"` for sampling from a supplied array or KDE. This is the
  largest single gap between *plausible-looking* and *realistic*.

- [ ] **Constraints and invariants.**
  A `Constraint` layer enforced after influences: inequality (`ship_date > order_date`),
  arithmetic (`total == qty * price - discount`), one-of and mutual exclusion, uniqueness on key
  columns, and row-level predicates with a repair-or-reject strategy. Today an invariant can only
  be *approximated* with a `computed` column.

- [ ] **Realistic domain providers.**
  Names, addresses, emails, phone numbers, companies, IPs, SKUs — locale-aware and *internally
  consistent*, so a generated email derives from the generated name and a city agrees with its
  postcode. `dtype="str"` with template pools is a construction kit, not a provider library.
  Likely an optional `faker`/`mimesis` bridge rather than a vendored provider set.

- [ ] **A serializable spec and a real CLI.**
  Define a YAML/JSON schema that round-trips a whole `Blueprint` — features, classes, influences,
  constraints. The current manifest records that a graph existed, not enough to rebuild it, and
  there is no `from_manifest`. Then ship `blueprint-synth generate spec.yaml --rows 1M --out
  data.parquet` and `blueprint-synth validate spec.yaml`. Unlocks CI fixtures, Airflow and dbt
  tasks, and non-Python users in one move, and makes a dataset reviewable as a diff.

## Tier 2 — structural capabilities

- [ ] **Multi-table / relational generation.**
  Customers → orders → line items, with declared foreign keys, cardinality distributions, and
  referential integrity guaranteed on emit. Influences should cross tables: a customer's `tier`
  shifts their orders' `basket_size`. The causal model is arguably a better fit for cross-table
  effects than a fitted copula.

- [ ] **Time series and event streams.**
  An entity-plus-timeline mode: per-entity trajectories, sessionised events, arrival processes,
  state machines (`trial → active → churned` with transition probabilities), and lagged
  influences. The `.trend()` / `.seasonality()` / `.spike()` modifiers gesture at this but operate
  on row *index*, which only coincidentally means time.

- [ ] **Fit a blueprint from a real DataFrame.**
  `Blueprint.fit(df)` → inferred dtypes, marginals, category frequencies, and candidate influence
  edges from pairwise and partial correlations, emitted as an **editable spec**. Explicitly
  structure learning that a human then reviews, not a black-box generative fit — that is both more
  honest and more useful. This is the highest-value onboarding path: users arrive with a
  production table they cannot share and want a shareable stand-in.

- [ ] **A quality and fidelity report.**
  `bp.report(reference_df=None)` — marginal comparisons, correlation-matrix deltas, a check that
  each declared influence actually moved its target by the intended magnitude, and
  constraint-violation counts. Today nothing tells you that a `+15%` influence silently hit zero
  rows.

## Tier 3 — enterprise and scale

- [ ] **Privacy-aware generation.** Differential-privacy budgets on fitted parameters,
  k-anonymity and rare-category collapsing, PII column tagging, and a "no source row is
  reproducible" attestation in the manifest. The gate for regulated buyers.

- [ ] **Streaming and out-of-core generation.** `emit_chunks(chunk_size=…)` yielding partitioned
  Parquet, with the RNG partitioned so chunk *k* is independently reproducible. Generation is fast
  today (1M numeric rows in ~0.02s) but strictly in-memory; the uuid4 and template-text paths are
  Python loops and are the first ceiling.

- [ ] **Dirty-data injection as a first-class layer.** Typos, encoding corruption, format drift,
  duplicate and near-duplicate rows, unit inconsistency, out-of-order events, and MAR/MNAR
  missingness rather than only the MCAR `nullable=`. The audience is ETL, data-quality, and dedup
  testing, which has no good declarative tool — and it retires the stubbed `OutlierClass`.

- [ ] **Ecosystem integrations.** A pytest fixture plugin, a dbt seed generator, a Great
  Expectations / Pandera bridge turning an existing validation suite into constraints, and a
  Polars backend. Being the easiest way to get *correlated* fixtures into an existing test suite
  is a more winnable position than competing head-on with generative-model vendors.
