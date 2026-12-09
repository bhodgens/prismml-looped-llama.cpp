# LoopMax deck mention - Implementation Leaf (01, loopmax-fold)

> **For the implementing agent:** Implement ALL tasks below. Commit the leaf doc
> on branch plan/loopmax first, then apply and commit the deck edits in the deck
> repos. Do NOT git checkout or switch branches anywhere. Do NOT edit repo root
> files other than this doc (issue #32 attribution ledger is a separate doc).

## Meta

- **Parent:** plans/loopmax-fold/master.md (if/when authored by orchestrator; tree otherwise tracked by issue #30)
- **Scope:** Deck materials only: `/Users/caimlas/loopedqwen-deck/index.html`,
  `/Users/caimlas/loopedqwen-deck-x/index.html`, `/Users/caimlas/loopedqwen-deck-x/post-copy.md`.
- **Dependencies:** none
- **Tracked upstream:** issue #30 (bhodgens/prismml-looped-llama.cpp) - LoopMax watch item

## Goal

Add the LoopMax paper (arXiv 2612.11533, github.com/haiquanlu/LoopMax, Apache-2.0)
as a related-work citation to the project's deck materials, with the mandatory
non-comparability caveat so no bare 9.9x claim can be read against our MTP numbers.

## Context

LoopMax (NUS, published 2026-12-06/08) is a speculative-decoding framework for
looped transformers: it drafts a 16-token block with a shallow pass of the
target's own frozen backbone reading the target's FINAL-LOOP per-layer KV
(final-loop memory lifts acceptance 16-30% over first-loop, paper Table 3);
shallow loops pre-verify and extend (k=8 matches); one full-depth pass verifies
several blocks. Mean greedy speedup 9.90x, tau 16.3, on H200 under SGLang,
on Ouro-1.4B/2.6B (R=4) and Huginn-3.5B (R=32).

Relevance to us: independent external validation that final-loop KV state is
the right place to read drafts from - the same per-pass KV-slot design our
looped graph exposes. NOT a speed comparison: their 9.9x is vs naive
autoregressive decoding on small pure-attention models with no trained draft
head; our MTP ratios (1.31-1.38x CUDA, 2.12-2.15x R9700) are trained-head
speedups on a T<=3 27B ternary looped trunk.

Neither deck currently has a dedicated sources slide (checked: no JetBrains
kvq / SealKV pattern present in the two deck index.html files; those citations
live in /Users/caimlas/loopedqwen-overview/index.html, out of scope). The
closest related-work/attribution locations are: deck 1 slide 7 note block
(repo links + open items), deck-x slide 6 "Credits / license" finegrid card.

## Tasks

1. Commit this leaf doc on plan/loopmax.
2. `/Users/caimlas/loopedqwen-deck/index.html`: add a Related-work line in the
   slide 7 (CTA) note block with arXiv id, repo, license, the final-loop-KV
   acceptance-lift point, issue #30 pointer, and the verbatim caveat.
3. `/Users/caimlas/loopedqwen-deck-x/index.html`: add the same citation as a
   one-entry Related-work block in the slide 6 "Credits / license" card
   (closest existing attribution location), with the verbatim caveat.
4. `/Users/caimlas/loopedqwen-deck-x/post-copy.md`: append a one-line
   Related-work attribution entry (not a tweet; character-count section is
   untouched) with the verbatim caveat.
5. Commit each deck repo separately. `/Users/caimlas/loopedqwen-deck` is not a
   git repo on disk - `git init` it, baseline-commit the existing tree, then
   commit this leaf's change, so the change has its own commit.

## Mandatory caveat (verbatim in every location; no bare 9.9x anywhere without it adjacent)

> LoopMax's 9.9x is vs naive autoregressive decoding on R=4-32 loop, 1.4-3.5B pure-attention models with no trained draft head; it is NOT comparable to our MTP speed ratios on a T<=3 27B ternary looped trunk.

## Acceptance checklist

- [ ] plans/loopmax-fold/01-deck-mention.md committed on branch plan/loopmax (no branch switch).
- [ ] No repo root files touched other than this doc; issue #32 ledger untouched.
- [ ] loopedqwen-deck/index.html contains the citation + verbatim caveat; committed (repo initialized if needed, change in its own commit).
- [ ] loopedqwen-deck-x/index.html contains the citation + verbatim caveat; committed with a clean working tree before/after scope check.
- [ ] loopedqwen-deck-x/post-copy.md contains the one-line entry + verbatim caveat; included in the deck-x commit.
- [ ] grep proves: every occurrence of "9.9" in the three files has the verbatim caveat sentence in the same block; zero bare 9.9x cells.
- [ ] deck-x slide 6 still fits 1280x720 (run fitcheck.js if playwright available; else keep the added text inside the existing card and report fit not machine-verified).
- [ ] All edits made with unique-anchor patches (needle asserted present exactly once); no blind str.replace.

## Completion report expectations

Report: exact files changed, commit hash per repo, the caveat sentence as it
appears in each deck, fitcheck result, and a Discovered issues section (may be empty).
