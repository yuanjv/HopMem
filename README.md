# HopMem — a bounded, auditable memory

**An associative memory that forgets on purpose — and can prove it didn't lose anything it shouldn't have.**

HopMem is a fixed-size memory with three properties you don't get from a vector database:

1. **Bounded.** It keeps at most `C` "atoms" (notes, tokens, ideas). When it fills up, it compresses — merging near-duplicates and evicting the least important — instead of growing forever.
2. **Evidence-monotone.** Compression *never fabricates confidence*. After any merge or eviction, the memory's evidence for every possible answer is ≤ what it was before (Theorem A). Forgetting is one-directional and honest.
3. **Auditable.** Every merge and eviction is logged in a ledger measured in *nats* of information. `audit` tells you exactly what the memory kept, what it merged, and what it forgot.

It is **not** a claim of better retrieval. Against a tuned nearest-neighbour baseline it is a *tie* in open geometry and wins only where duplicates cluster. Its contribution is the **bounded state itself**: O(1) memory in stream length, provably bounded forgetting cost (≤ ½ nat per forced merge), and a gate that abstains instead of hallucinating.

---

## Try it: the note taker (the real-life demo)

A bounded, deduplicating, abstaining notebook. Add notes, ask questions, audit what it remembered and what it forgot.

```bash
python hopmem_notes.py add "Call the landlord about the lease on Friday."
python hopmem_notes.py add --file week.md --lines        # one note per line
python hopmem_notes.py ask "when is the lease due" --topk 3
python hopmem_notes.py ask "what is the capital of France"   # -> ABSTAIN
python hopmem_notes.py list --ideas 10
python hopmem_notes.py audit                              # ledger + what it forgot
```

What you see with a full week of notes at capacity `C=8`:

- **Verbatim duplicates merge** (dose doubles, provenance unions): the repeated "standup is 9:30" becomes one heavier atom.
- **Near-verbatim notes merge** when close enough; loose paraphrases (cos ≈ 0.84) do *not* — that's the angular-resolution limit, shown honestly.
- **When full, it evicts** the lightest atom. `audit` lists exactly what was forgotten and the nat ledger.
- **It abstains** on questions whose answer was evicted (`gate ABSTAIN`) — no hallucinated notes.

Honest limits: resolution is **angular, not semantic**; it's a recency × surprise *scratchpad*, not a knowledge base. Forgotten notes stay on disk in `notes.pt` — they're just out of the foreground memory. Bump `--C` to keep more.

---

## Try it: the mini-LM (perplexity benefit)

A tiny trainable adapter that turns HopMem's recall into **induction** on a frozen base LM, by untying keys from values (§23.7): keys are atom directions, values are the *next-token* distribution each atom predicts.

```bash
python hopmem_refit.py --ckpt hopmem_theta.pt --center --also_omega --law_steps 300 --save refit.pt
python hopmem_lm_train.py --ckpt refit.pt --task copy --train_steps 200 --sweep_C 8 16 32 64
python hopmem_lm_train.py --ckpt refit.pt --task text --train_steps 200
```

Measured on the copy task (GPT-2 can't predict random repeated spans; the memory can):

| mode | overall ppl | copied-span ppl |
|---|---|---|
| base GPT-2 | 39,981 | 38.06 |
| **+HopMem (gated)** | **38,084 (+4.7%)** | **19.63 (−48%)** |
| +forced (no gate) | 284,292 (**7× worse**) | 63.93 |

The **abstention gate is load-bearing**: forced copy hallucinates a wrong token everywhere and is 7× worse; the gated version copies only where it matches and abstains elsewhere. On real text there's no benefit (GPT-2 already models it) — the adapter learns to abstain, which is the correct behavior.

---

## The approach

**State.** At most `C` atoms, each a unit direction `z`, a log-dose `ℓ`, and a ledger `Λ`. Dose `α = e^ℓ` is recency × surprise:

$$\ell_i(t_q)=\ln\big(a_i(1-\varepsilon_i)\big)-\omega\sum_{j>i}s_j-\Gamma(t_q-t_i),\qquad a_i=1-e^{-\omega s_i}.$$

Importance `s` sets the injected dose; `Γ` decays with age; `ω` dilutes with later writes.

**Readout.** A Gibbs posterior with a null class and a calibrated abstention gate — decide before descend:

$$F(u)=\frac{1}{\beta}\ln\Big(e^{\beta q\cdot u+\kappa}+\sum_i\alpha_i e^{\beta z_i\cdot u}\Big),\qquad \text{commit iff }\mathrm{gap}(q)>\ln\tau\text{ at }u=q.$$

If no atom clears the null, the memory **abstains** and returns the cue unchanged.

**Compression (parameter-free).** When atoms > `C`, in order:

$$\text{1. delete gate-dead atoms}\;\to\;\text{2. merge if }\beta(1-G_{ij})\le1\;\to\;\text{3. else }\arg\min\frac{A}{S}\min\big(\beta(1-r),\ \mathrm{softplus}(\ell_l-\ell_h)\big).$$

Step 2 is the resolution gate (merge what the readout can't distinguish). Step 3 picks the cheaper of *fuse* (merge, cost `δ_fuse = β(1−r)`) and *evict* (drop the lighter, cost `δ_evict`). Both costs are debited to the nat ledger.

---

## The math that makes forgetting safe

- **Theorem A (evidence domination).** For every probe `u`, the post-compression evidence is ≤ the pre-compression evidence, for both fuse and evict. Compression never fabricates confidence. *Measured: 0 violations / 20,000 queries.*
- **Theorem B (commutation).** Time-decay and write-dilution commute with compression and the gate.
- **Theorem E′ (bounded cost).** Any forced merge costs `δ_fuse ≤ ½` nat (sharp bound → ¼ for large β). *Measured: max 0.2516 ≤ 0.2520.*
- **Exact incremental Gram.** Merges update the Gram in O(C) with drift ~7e−16.

All of these run as the 47-check self-test suite (`python hopmem.py selftest`).

---

## Results

**Theorems + unit checks (all pass):** state invariants, convex write, Gibbs descent for every β>0, decide-before-descend, evidence domination, commutation, bounded debit ≤½ nat, debit dominance, exact Gram. **47/47 checks.**

**The duplicate-sweep closure (50 seeds, two devices):**

| comparison | result |
|---|---|
| Canonical beats `ward` at saturation | **−6.47σ** CUDA; device-consistent |
| Canonical beats tuned kNN at *moderate* density | **−8.7 to −11.7σ**, both devices |
| Canonical beats `debit` at saturation | ≈ −0.006 present loss, both devices |
| Canonical vs tuned kNN at saturation | device-sensitive tie (CUDA +2.29σ / CPU −1.97σ) |
| Canonical vs tuned kNN in spread | parity |

**The law re-fit (§23.5).** Frozen-law transfer was falsified (Σ = −19.5). Re-fitting the recency prior Γ on the cue-free marginal law (Stage P) restores it:

| metric | before | after |
|---|---|---|
| Σ (nats) | −19.53 | **−3.77** |
| present below absent median | 62.3% | **0.0%** |
| abstention on absent | 0.000 | **1.000** |
| present loss (C=32) | 0.378 | **0.093** |

The *law*, not the readout, was the transfer failure. Perfect worst-case separation is still open (Σ = −3.77); coverage / importance-alignment is the remaining lever.

**LM perplexity benefit (§23.8).** Measured on the copy task (above). Induction works via the untied key/value; the gate is essential. Real text: no benefit (correct — the base already models it).

**Falsified / withdrawn:** beats tuned kNN on present-or-absent; compression beats tuned kNN at matched C in spread; LM null prior transfers with the law frozen. The ledger (60+ withdrawn claims) is in §21.

---

## What it is not

- Not a vector database or semantic search engine — resolution is angular.
- Not a general LM enhancer — the benefit is on recall/induction where the memory has information the base lacks.
- Not exact recall below the resolution limit (~1/β).
- Not order-independent; not a β-independent ledger.

---

## Files

| file | purpose |
|---|---|
| `hopmem.py` | the state machine, compression policy, readout, 47-check self-test |
| `hopmem_notes.py` | **the real-life demo** — bounded, auditable note taker |
| `hopmem_refit.py` | Stage-P law re-fit (the gate to the mini-LM) |
| `hopmem_lm_train.py` | mini-LM: untied-KV adapter + held-out perplexity |
| `hopmem_demo.py`, `hopmem_diag.py`, `hopmem_stats.py` | applied demo, diagnostics, measurement batteries |
| `hopmem_lm.py` | the GPT-2 interface (§23) |
| `spec_checks.py`, `hopmem_theta.pt` | checks, trained checkpoint |

Install: `pip install -r requirements.txt` (torch, transformers, sentence-transformers).

---

## The consolidated spec

The full mathematics, proofs, measurement protocol, metric-hygiene rules, and the complete claim ledger live in the sectioned spec (`§1` claim ledger → `§24` self-check suite). Section numbers are stable so code references (`spec 4.5`, `4.6`, `17.6`, `23`, `section 24`) stay valid. Read §1 first.

**The one-line summary:** a bounded associative state with an auditable, evidence-monotone compression channel that matches a tuned nearest-neighbour baseline at O(1) cost per token, beats it where duplicates cluster, turns recall into induction, and abstains instead of hallucinating.