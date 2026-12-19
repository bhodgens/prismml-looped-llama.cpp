import gdb

# Break on the LAST tensor_set of enable (ridx upload, store.cpp:1143 known
# pattern: after the tile block). At that point read tk16_all->buffer via the
# store 'this' captured at enable entry.
gdb.execute("break llama_kvq_store::enable")
gdb.execute("run")
thisv = None
f = gdb.selected_frame()
blk = gdb.block_for_pc(f.pc())
b = blk
while b:
    try:
        for s in b:
            if s.name == "this":
                thisv = s.value(f)
    except Exception:
        pass
    b = b.superblock
if thisv is None:
    # rdi at entry holds this
    thisv = gdb.parse_and_eval("$rdi")
print("store this = %s" % thisv)
store = thisv.cast(gdb.parse_and_eval("(char *)0").type.pointer()).dereference() if False else None
# read tk16_all via field offset search: use the type if available in this TU
try:
    st = gdb.Value(int(thisv)).cast(gdb.lookup_type("llama_kvq_store").pointer())
except Exception:
    # -g1 keeps the class? try without scope
    st = None
if st is not None:
    tk = st["tk16_all"]
    if int(tk) != 0:
        tkd = tk.dereference()
        print("TK16 buffer=%s data=%s" % (tkd["buffer"], tkd["data"]))
