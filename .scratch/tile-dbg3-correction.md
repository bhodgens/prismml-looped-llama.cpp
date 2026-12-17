# dbg3 CORRECTION: the stall is in PROMPT PROCESSING, before publish (2026-12-13)

Correction to tile-dbg3-stall.md: dbg3 DID progress into prompt processing - the
log has no 'published' lines because the publish never happened. The run sequence:
store enabled -> JOIN tile block fired ONCE (layer 0, ub_hi 2, tk16 present) ->
prompt processing began -> the run sat processing until the 3600 s jobd timeout
killed it (SIGABRT/134 from the jobd kill, not a kernel crash - no assert line).

Read again: 'kvq-dbg: copy hit layer 0 kind 1' = ONE join across the whole run.
The T=1 graph has 16 kvq layers, each with a JOIN trigger; 126K prompt = many
ubatches; we saw exactly one join. So after the first tile-refresh attempt
(refresh skipped: p0=4 > p1=2 - ub_hi was 2 at that join, i.e. an EARLY decode
ubatch before the prompt positions advanced), the joins STOPPED firing.

Wait - ub_hi 2 at the first join means this join ran during the first decode
ubatch (positions 0-3), not prefill. Prefill ubatches run the whole 126K prompt
through 16 kvq layers each - each should place its trigger and call copy().
1 join total = the prefill graph didn't route the triggers, OR the sched copy
callback only fires for host-weight inputs on SPLITS, and the prefill graph had
no split at the trigger (everything stayed on one backend, no copy needed).

That's the real insight: the copy callback fires only when the trigger tensor
is an INPUT THAT MUST BE COPIED between backends. In the pf2/pf3-era cells the
135/15-chunk publishes came from the PUBLISH fit path calling the store
directly, not from joins. The JOIN triggers fire only when the graph has a
split at that point. So tile writes tied to JOIN callbacks fire only when the
sched splits the graph at the join - unreliable by construction.

## Conclusion
The JOIN-callback wiring cannot be the tile-write trigger for the pre-decode
design: whether it fires depends on the scheduler's split layout, not on data
flow. The correct trigger is the publish itself (the fit pass already touches
every row) - i.e. tile decode belongs in publish_fit_range / the join upload
path called from the store's own publish code, not in the sched callback.

Also noted: EXIT=134 was jobd's timeout kill during prompt processing (no
assert, no crash - 11591 lines of normal init+processing logs). The 'server
never ready' reading was wrong: the server WAS processing; my SUMMARY grep just
matched no 'Generation:' because generation never started within the window.
