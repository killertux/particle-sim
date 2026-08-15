# plan.md — Random config generator CLI (`gen`)

Status: **PLANNED** (implementation pending; another agent implements).

## 0. Why

Hand-writing a `config.toml` with a working chemistry is fiddly, and — as the tuning
effort showed — it's easy to write a metabolism that dead-ends (a color that can never be
produced, or that can never be removed). This feature adds a `gen` CLI command that
interactively asks a couple of questions and generates a random-but-valid config, with two
**hard guarantees** baked into the generation algorithm:

- **G1 — reachability:** every non-source color can be produced by some chain of
  transformations starting from the source colors. (No color is "unreachable garbage".)
- **G2 — extinction:** every color (including sources) can be removed by some chain of
  transformations ending in an empty-product ("death") rule. (No color piles up forever
  with no way out.)

Balance/steady-state is explicitly **not** part of this feature's contract (that was the
hard part we tuned by hand) — the generator guarantees the two *graph* properties above,
which are what "the chemistry is well-formed" means.

---

## 1. Feature overview

```sh
cargo run -- gen                          # interactive
cargo run -- gen --colors 8 --sources 2 --extra 6 --seed 42 --out world.toml
```

- Prompts (stdin) for anything not given as a flag: **number of colors**, **number of
  source colors**, **number of extra reactions**, **output filename**.
- Everything else is generated randomly from sensible ranges.
- The output is a complete, valid `.toml` that round-trips through `Config::from_toml`.

---

## 2. The two guarantees, formalized

Let `Colors = {0..N}` and `Sources ⊆ Colors`. A rule is `ingredients → products`
(`products` may be empty = death).

**Derivability (G1).** `derivable(c)` iff `c ∈ Sources`, or there is a rule with
`c ∈ products` and **all** of whose ingredients are derivable. (This is an AND-hypergraph
reachability, not a plain BFS.)

**Extinguishability (G2).** `extinguishable(c)` iff there is a rule with `c ∈ ingredients`
whose products are empty, **or** whose products are all extinguishable. (Mirror of G1,
walked backward toward death rules.)

Both are monotone under adding rules (extra rules can only *help*), which the algorithm
exploits: build a minimal "backbone" that forces both properties, then add free-form
random rules on top.

---

## 3. The algorithm

### 3.1 Inputs

| question | flag | default | validation |
|---|---|---|---|
| number of colors | `--colors N` | 7 | `N >= 2` |
| number of source colors | `--sources S` | 1 | `1 <= S <= N` |
| extra reactions | `--extra K` | 6 | `K >= 0` |
| output file | `--out FILE` | `generated.toml` | — |
| seed | `--seed SEED` | OS entropy | any `u64` |

### 3.2 Colors

Generate `N` **distinct** 24-bit colors: repeatedly draw `r,g,b ∈ 0..=255` (via the seeded
`ChaCha8Rng`), reject until the hex `#RRGGBB` is unique in the set.

### 3.3 Sources

Shuffle the colors; take the first `S` as sources. Each source gets a random position
(`x,y ∈ [0,size)`) and a random `rate ∈ [0.5, 3.0]`.

### 3.4 The backbone (this is the guarantee engine)

Let `src = [s_0 .. s_{S-1}]` (first is the **root**) and `ns = [n_0 .. n_{M-1}]` (the
`M = N - S` non-source colors, in random order).

**Case `M == 0`** (every color is a source — reachability is trivially true): emit one
death rule per source, `{s_j} → ∅`.

**Case `M >= 1`:** emit the chain

```
{s_0} → {n_0}
{n_0} → {n_1}
 ...
{n_{M-2}} → {n_{M-1}}
{n_{M-1}} → ∅            # death (the terminal sink)
{s_j} → {n_0}            # for each non-root source j = 1..S-1
```

**Proof sketch.**
- *G1:* by induction, `n_i` is derivable for every `i` — `n_0` from `s_0`, and
  `n_{i+1}` from `n_i`. So every non-source is derivable.
- *G2:* `n_{M-1}` is extinguishable (`→ ∅`); by backward induction each `n_i` is
  extinguishable (`→ n_{i+1}`); `s_0` and each `s_j` are extinguishable (`→ n_0`).

Every backbone rule is **1 ingredient → 1 product** (or `1 → ∅`), quantity `1`, no
co-ingredients, so the invariant is exact and trivially auditable. `max_firings` is random
`∈ [1, 10]` (rate flavor only — it does not affect the guarantee). Backbone rules may
optionally get a **blast** (`release_speed`, `blast_radius`) since they are single-product
(recoil needs ≥2 products, so it is left to the extras).

### 3.5 Extra reactions (richness, guarantees preserved)

Emit `K` random rules. For each: pick a random arity — e.g. `1→1`, `2→1`, `1→2`,
`2→2`, `1→∅`, `2→∅` — with random **existing** colors and random quantities
`∈ [1, 3]`. Randomize `radius ∈ [min_radius, 2·max_radius]`, `max_firings ∈ [1, 10]`, and
(with some probability) `release_speed ∈ [0, 8]` / `blast_radius ∈ [0, 1.5·max_radius]`.

Because G1/G2 are monotone, these can never break the backbone's guarantees; they only add
more production and death paths.

### 3.6 Attraction matrix

For each unordered pair `{i, j}` (including `i == j`), with probability ~`0.4`, emit a
`[[particles-attraction]]` with a random `attraction ∈ [-1.0, 1.0]`. Emitting each pair at
most once keeps the "first rule wins" symmetry semantics unambiguous.

### 3.7 World / physics parameters

Random within sensible ranges (defaults shown are the existing `config.rs` defaults):

| key | range |
|---|---|
| `x_size`, `y_size` | `512..=2048` (random) |
| `dt` | `0.05..=0.15` |
| `particle_radius` | `1.0..=4.0` |
| `min_radius` | `10.0..=30.0` |
| `max_radius` | `min_radius + 20 ..= min_radius + 80` (strictly `> min_radius`) |
| `repel` | `0.5..=1.5` |
| `friction` | `0.0..=0.5` |
| `initial_speed` | `0.0..=15.0` |
| `force_scale` | `0.5..=2.0` |
| `workers` | `8` (fixed) |
| per-color `count` | `300..=3000` |

### 3.8 Serialize and self-verify

1. Assemble a `RawConfig` (see §5) from all the above.
2. `toml::to_string(&raw)` → the config text.
3. **Self-verify:** parse it back with `Config::from_toml`, then run the two fixpoint
   checks (§6). If either fails (a bug in the generator), return an internal error rather
   than writing a broken file.
4. Write the file (or print to stdout if `--out -`).

---

## 4. CLI design

`main.rs` gains a `gen` subcommand (clap derive), alongside `run`/`play`. Behavior:

- `#[arg(long)] colors: Option<usize>`, `sources`, `extra`, `seed`, `out`.
- For any missing value, prompt on stdin (`How many colors? [7] `), accept Enter for the
  default, re-prompt on invalid input (e.g. `sources > colors`).
- Print a one-line summary before/after writing: `N colors, S sources, R reactions →
  wrote FILE.toml (reachable ✓, extinguishable ✓)`.

No window is opened; `gen` never touches `render` or the sim runtime.

---

## 5. Code changes

1. **`src/config.rs`** — add `#[derive(Serialize)]` to the private `RawConfig`,
   `RawParticle`, `RawSource`, `RawTransformation`, `RawIngredient`, `RawAttraction`, and
   add a `Serialize` impl for `Color` that writes its `#RRGGBB` hex string (mirroring its
   existing `Deserialize`). The existing `#[serde(rename = "particles-transformations")]`
   attributes apply to serialization too, so the keys come out right. (Defaults will be
   emitted explicitly — verbose but valid.)
2. **`src/generate.rs`** (new, library module) — the generator:
   - `pub struct GenOptions { colors, sources, extra, seed: Option<u64> }`.
   - `pub fn generate(opts: &GenOptions) -> Result<String, GenerateError>` — builds the
     `RawConfig`, serializes, self-verifies, returns the TOML string.
   - `fn all_reachable(...)`, `fn all_extinguishable(...)` (§6) as `pub(crate)` for tests.
   - Uses `rand_chacha::ChaCha8Rng` seeded from `opts.seed` or `rand::random::<u64>()`
     (the generator's RNG is **not** the sim's determinism RNG — it only shapes the config
     text, which is then deterministic when run).
3. **`src/lib.rs`** — `pub mod generate;`.
4. **`src/main.rs`** — the `gen` subcommand: parse flags, prompt for missing inputs, call
   `generate`, write the file.

---

## 6. Verification algorithms (precise)

```text
all_reachable(colors, sources, rules):
    derivable = set(sources)
    loop:
        changed = false
        for rule in rules:
            if rule.products is empty: continue            # death rule
            if all(ing.color in derivable for ing in rule.ingredients):
                for prod in rule.products:
                    if prod.color not in derivable:
                        derivable.add(prod.color); changed = true
        if not changed: break
    return derivable == colors

all_extinguishable(colors, rules):
    extinguishable = {}
    loop:
        changed = false
        for rule in rules:
            ok = (rule.products is empty) or
                 all(prod.color in extinguishable for prod in rule.products)
            if ok:
                for ing in rule.ingredients:
                    if ing.color not in extinguishable:
                        extinguishable.add(ing.color); changed = true
        if not changed: break
    return extinguishable == colors
```

Both run in `O(iterations · rules · max_arity)`, `iterations <= N`, so they're cheap for
any realistic `N`. They are the *acceptance test* for the generator, run inside `generate`
(§3.8) and as unit tests.

---

## 7. Tests

**`src/generate.rs` unit tests:**
- *Guarantee property (the important one):* for a grid of `(N, S)` — e.g. every
  `N ∈ 2..=10`, every `S ∈ 1..=N`, several seeds — generate and assert
  `all_reachable` and `all_extinguishable` both hold.
- *Round-trip:* the returned string parses via `Config::from_toml` for many seeds.
- *Determinism:* same `--seed` → byte-identical TOML; different seeds differ.
- *Edge cases:* `S == N` (all sources → death rules only); `S == 1`; `N == 2`.
- *Distinctness:* generated colors are all distinct.

**`config.rs`:** a test that a hand-built `RawConfig` serializes and re-parses identically
(round-trip of the new `Serialize` derives), and that `Color` serializes as `#RRGGBB`.

**No sim/golden changes** — the generator doesn't touch the simulation or existing
configs; `perf.toml`/`collide.toml`/`emit_transform.toml`/`config.toml` are untouched.

---

## 8. Docs to update

- **README.md** — a "Generating random configs" section: the `gen` command, the questions,
  the two guarantees (reachability + extinction), and the note that balance is *not*
  guaranteed.
- **AGENTS.md** — repo map entry for `src/generate.rs`; a gotcha that the generator's RNG
  is config-generation-only (not part of the sim determinism tuple), and that it guarantees
  G1/G2 via a backbone chain + monotone extras.
- **ARCHITECTURE.md** — decision log row for the generator (backbone-chain construction +
  fixpoint verification; why balance is out of scope).

---

## 9. Acceptance criteria

- `cargo run -- gen --colors 8 --sources 2 --seed 1 --out /tmp/g.toml` writes a file that
  `Config::from_toml` accepts.
- For the generated file: every non-source color is derivable from a source, and every
  color is extinguishable (checked by the generator itself and by the unit tests).
- `cargo run -- gen` (interactive, Enter for defaults) works without crashing on EOF.
- Full test suite stays green (no sim/golden changes).

---

## 10. Risks / non-goals

- **Balance is not guaranteed** (and not attempted): a random config may drift/oscillate
  like our hand-tuned ones did. Out of scope; the user tunes afterward (the two guarantees
  only ensure the chemistry is *well-formed*, not *stable*).
- **`Serialize` on `RawConfig` emits defaults verbatim** (verbose TOML) — acceptable; a
  later polish pass could add `skip_serializing_if` to omit defaults.
- **Non-goals:** a "nice" TOML pretty-printer with hand-written comments; config *editing*
  or validation of arbitrary user TOML; any change to the sim physics or the existing
  configs.
