import gdb

# SIGABRT stop (handle not stop by default in batch? it stopped). tk16 buffer
# zeroed already. The watchpoint never fired a report => the zeroing happened
# WITHOUT the memory being written via CPU store visible to hw watchpoints?
# HW watchpoints are limited (4 slots) and need the address mapped at set time
# - it was mapped (tensor exists at bp 1138). No watchpoint hit => the buffer
# field was NEVER written with a non-zero value in THIS process... but the
# crash log at enable DID show assignment code exists. Unless the SIGABRT
# arrived BEFORE the watchpoint was set? No: watch set at bp 1138 which is
# after assignment.
# CONCLUSION path: check whether ->buffer was EVER non-zero: it was assigned
# at line 1111 from buf_tiles.get() - which returns the buffer ptr. Unless
# buf_tiles.get() returned NULL at that point! Then ->buffer = NULL legally.
# Check: in this same stop, print the tensor's ->data (also assigned from
# get_base). data read earlier = 0x0 TOO. So BOTH ->data and ->buffer are 0
# at crash time while line 1110/1111 assigned them non-null at enable... OR
# the assignment never ran because the branch taken was the malloc-FAIL
# branch (1116-1121) which sets tk16_all = nullptr... but the tensor struct
# itself would still exist in the ctx with name kvq_tk16 - and l.t.tk16
# would still point at it! CHECK: the fail branch nulls tk16_all but NOT
# l.t.tk16 (loop 1128-1131 is in the else branch). But write paths check
# tk16_all (null) - tile_upload checks tiles_stage/buf_tiles - both null ->
# early return... but the crash IS in tile_upload -> kvq_test_tile_upload!
# Contradiction unless a DIFFERENT store instance... OR the else branch ran,
# assigned data/buffer, and something zeroed them later: ggml_backend_buffer
# FREE zeroes? tensor_free? ggml_free of ctx_tiles doesn't touch fields.
# KEY: buf_tiles.reset() at line 1117 (malloc fail path) DESTROYS the buffer
# AND the else-branch assignments never ran. But then tiles_stage null ->
# tile_upload early-returns. UNLESS tiles_stage was malloc'ed OK but the
# branch misjudged? Verify by reading tk16->data at the abort: 0x0 means
# get_base assignment never happened (data would hold a CUDA VA).
# So the FAIL path ran! Which one? 'device allocation failed' branch sets
# buf_tiles null AND tk16_all null; 'staging malloc failed' branch also nulls
# both + ctx reset. Either way tk16_all==null afterwards. But the crash back-
# trace shows kvq_test_tile_upload called with a NON-NULL tensor (0x7fff...
# is a heap ptr)... from tile_upload which guards !tiles_stage || !buf_tiles.
# UNLESS this is a SECOND enable() call: enable ran twice (a re-init), and
# the SECOND run took the alloc-fail path (VRAM exhausted after the graph
# grew), nulling tk16_all, while layer->t.tk16 still points at the STALE
# tensor from run 1 (data+buffer now stale: buffer freed at reset()!). The
# stale tensor's buffer field would still hold the OLD buffer pointer though
# - not 0. Hmm. Unless ctx_tiles.reset() in run2 frees the ggml ctx whose
# pool owned the tensor struct memory -> the tensor struct memory itself is
# FREED (poisoned/zeroed by the allocator) -> reading ->buffer gives 0!
# And tile_upload's guard uses buf_tiles (null in run 2) => early return...
# STILL contradiction. UNLESS the guard passed because in run 2 the tiles
# SUCCEEDED (buf non-null) but tensors were re-created and the LOOP 1128
# re-pointed l.t.tk16 to the NEW tensor... which has buffer assigned. ARGH.
# Print more: the crash tensor data field = 0. ggml_new_tensor sets data=0
# until allocated. So the crashed-on tensor is a tensor that was created but
# NEVER given data/buffer = the ctx-allocated tensor whose assignment lines
# did NOT run = a SECOND enable() that took the FAILURE branch (buffer alloc
# failed OR staging malloc failed) while l.t.tk16 of every layer still
# points to THIS NEW NULL-BUFFERED tensor (loop 1128 does NOT run on the
# fail path - wait it's inside the else). Actually if enable() ran TWICE:
# run1 success: l.t.tk16 = T1 (valid). run2: new ctx, T2 created, alloc FAIL
# branch: buf null, tk16_all=null, ctx reset - l.t.tk16 STILL = T1 (valid!)
# -> no crash. If run2 SUCCEEDED: l.t.tk16 = T2 valid. Hmm no path leaves
# l.t.tk16 pointing at a never-allocated tensor...
# UNLESS the layers loop at 1128 points l.t.tk16 = tk16_all BEFORE the
# assignment lines? No, 1128 is after.
# Read the ggml log lines in this run for 'failed' warnings:
gdb.execute("frame 8")
print("check log")
