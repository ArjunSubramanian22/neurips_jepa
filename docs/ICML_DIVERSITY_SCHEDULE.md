# Schedule to the ICML 2027 deadlines (written 26 December 2026, 05:30 CST; order updated 06:30)

**Order approved by the user (26 December 2026), with one approval for all of it:**
1. Finish the sweep extension and item F tuning, then stop at "ready for review".
2. While item F is under review, run in this order: B1024 planning, the DCS go/no-go (moved up from 1 January), item 6 (official LeWM model), item 5 (VICReg), then item 4 (E1 replication).
3. Item 4 is last and is the first of these to cut.
4. Item F's final runs wait for the user's go-ahead.

The table below is the earlier draft. Its dates for items 4–6 and the benchmark move earlier accordingly.

**Deadlines:** abstract on 14 January, paper on 22 January. The user submits both.

**Writing is protected from 12 to 22 January, 11 days, above the 7-day minimum.**
- No new experiment starts after 8 January.
- From 9 to 11 January only reruns required by a logged amendment are allowed, plus figures.

**Queue capacity:** 3 slots. The RAM guard can drop it to 2, so the hours below are padded by about 30%. Every hour figure is a queue estimate from measured costs, not a result.

| Dates | Queue (needs approval unless marked queued) | Desk (no compute) |
|---|---|---|
| 26–27 Dec | **Queued:** the post-hoc sweep extension (~4 h), then item F tuning (~19 h), then "ready for review" (about 27 Dec, evening). | A: wording and figures. B: scoping (this note). C: theory draft. |
| 28 Dec | **Queued:** B1024 planning (~2.5 h). Then items 4–6 (E1 replication, VICReg, official LeWM model), ~15 h. Item 6's protocol is frozen first. *These were approved earlier but are not in the queue, and per "desk work only" they wait for your go-ahead.* | Paper sections 1–3 drafted from the outline. |
| 29–31 Dec | Item F final runs: 54 pipelines plus 16 pool builds, ~35 h (~45 h padded). After your review of tuning. | Theory: check the model against existing runs (post hoc). |
| 1 Jan | Benchmark go/no-go (§4 of the scoping note), ≤ 6 h. After approval of the 833 MB DAVIS download and the 0.03 MB DCS wheel. | |
| 2–4 Jan | If GO: the benchmark follow-up (K sweep, 3 seeds, Reacher planning, official-model replication), ~12 h. Separate approval. | Results sections. |
| 5–8 Jan | Buffer: amendment reruns, any item that slipped. | Figures final; appendix. |
| 9–11 Jan | Amendment reruns only. | Full draft complete. |
| 12–22 Jan | None (the queue can stay idle). | Writing, internal hostile review, abstract text by 13 Jan for your 14 Jan submission, final PDF by 21 Jan. |

**Compute total:** about 100 queue-hours, against about 312 slot-hours available before 8 January at 3 slots. The binding constraint is approval latency, not machine time. Each approval that waits a day moves its block a day, and the 5–8 January buffer absorbs about 4 such days.

## What to cut first (in order)

1. **Item F weak arms**, in the protocol's order: h (no-source baseline), then f (weak by construction at K = 64), then the second recipe check.
2. **E1 replication (item 4).** E1 is already exploratory support; the headline rests on E2 and E3b.
3. **The benchmark follow-up beyond go/no-go.** Report the go/no-go as is, with its stop rule.
4. **VICReg (item 5).** Without it the paper says "for SIGReg-regularised JEPAs" and does not claim generality across regularisers.
5. **Item F seeds:** use 3 seeds (3–5) for every arm instead of 5 for arms a, b and g, and state the lower power.

Keep to the end:
- the official LeWM model test, which defends "this is not an artefact of our model";
- the benchmark go/no-go, which defends "this is not an artefact of our environments".

**Theory needs no compute.** If the proof does not close by 8 January, it goes in an appendix as a heuristic model with its assumptions listed, and is not claimed as a theorem.
