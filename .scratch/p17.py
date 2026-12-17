import gdb

found = None
for fi in range(8):
    try:
        gdb.execute("frame %d" % fi)
    except Exception:
        break
    f = gdb.selected_frame()
    fn = str(f.function() or "")
    if "kvq" not in fn and "llama" not in fn:
        continue
    blk = None
    try:
        blk = gdb.block_for_pc(f.pc())
    except Exception:
        pass
    while blk:
        try:
            syms = list(blk)
        except Exception:
            syms = []
        for s in syms:
            if s.name in ("this", "store") and s.is_variable:
                try:
                    v = s.value(f)
                    found = (fi, s.name, v)
                    print("FOUND frame %d sym %s = %s (%s)" % (fi, s.name, v, fn))
                except Exception:
                    pass
        blk = blk.superblock
    if found:
        break

if not found:
    print("no this found in any kvq frame")
