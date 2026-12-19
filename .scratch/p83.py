import gdb

gdb.execute("frame 2")
f = gdb.selected_frame()
pc = int(f.pc()) & (2**64 - 1)
blk = gdb.block_for_pc(pc)
vals = {}
b = blk
while b:
    try:
        for s in b:
            if s.name in ("tk16", "tv16", "tk_step", "tv_step", "slot", "cap16",
                          "C", "G", "D", "p", "g", "n", "lo", "hi", "p_page0",
                          "p0", "p1", "n_sink", "cap", "ROW") and s.name not in vals:
                try:
                    vals[s.name] = s.value(f)
                except Exception:
                    pass
    except Exception:
        pass
    b = b.superblock
for k, v in vals.items():
    print("F2 %s = %s" % (k, v))
