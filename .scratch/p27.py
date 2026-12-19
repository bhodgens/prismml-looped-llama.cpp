import gdb

# try every frame 8/9, all block vars, print tk16/tv16 bearing ones
for fi in [8, 9]:
    try:
        gdb.execute("frame %d" % fi)
    except Exception:
        break
    f = gdb.selected_frame()
    print("FRAME %d: %s" % (fi, str(f.function())[:70]))
    blk = gdb.block_for_pc(f.pc())
    while blk:
        try:
            syms = list(blk)
        except Exception:
            syms = []
        for s in syms:
            if s.name in ("l", "tk16", "tv16", "this"):
                try:
                    print("  %s = %s" % (s.name, s.value(f)))
                except Exception as e:
                    print("  %s err %s" % (s.name, str(e)[:50]))
        blk = blk.superblock
