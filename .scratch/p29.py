import gdb

# read l->t.tk16->buffer manually: layer& in rdi at tile_upload entry (frame 8).
# layer layout: need offset of t in layer. Use the type info from the -g1 TU.
gdb.execute("frame 8")
rdi = int(gdb.parse_and_eval("$rdi"))
print("layer_ptr = 0x%x" % rdi)
try:
    lay_t = gdb.lookup_type("llama_kvq_store::layer")
    print("layer size", lay_t.sizeof)
    # find member offsets by trying to read t.tk16 through a fabricated pointer
    p = gdb.Value(rdi).cast(lay_t.pointer())
    t = p["t"]
    tk = t["tk16"]
    tv = t["tv16"]
    print("tk16 ptr =", tk)
    if int(tk) != 0:
        tkd = tk.dereference()
        print("TK16 name=%s buffer=%s data=%s" % (tkd["name"], tkd["buffer"], tkd["data"]))
    print("tv16 ptr =", tv)
    if int(tv) != 0:
        tvd = tv.dereference()
        print("TV16 name=%s buffer=%s data=%s" % (tvd["name"], tvd["buffer"], tvd["data"]))
    print("li =", p["li"])
except Exception as e:
    print("err", str(e)[:200])
