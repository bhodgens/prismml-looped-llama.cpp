import gdb

# rdi at frame 8 is not the arg (that frame is past the call). Frame 7 shows
# kvq_test_tile_upload inlined with tk16/tv16 args in the -g1 tables? It said
# line 247 with tk16 visible in the frame listing. Use the frame's *args* via
# read_var on frame 7's pc-block after selecting frame 7.
gdb.execute("frame 7")
f = gdb.selected_frame()
blk = gdb.block_for_pc(f.pc())
found = {}
b = blk
while b:
    try:
        syms = list(b)
    except Exception:
        syms = []
    for s in syms:
        if s.name in ("tk16", "tv16", "stage", "off", "slice", "li", "G", "cap16", "D") and s.name not in found:
            try:
                found[s.name] = s.value(f)
            except Exception:
                pass
    b = b.superblock
for k, v in found.items():
    print("F7 %s = %s" % (k, v))

# deref tk16
if "tk16" in found:
    tk = found["tk16"].dereference()
    print("TK16 name=%s buffer=%s data=%s view_src=%s" % (tk["name"], tk["buffer"], tk["data"], tk["view_src"]))
if "tv16" in found:
    tv = found["tv16"].dereference()
    print("TV16 name=%s buffer=%s data=%s view_src=%s" % (tv["name"], tv["buffer"], tv["data"], tv["view_src"]))
