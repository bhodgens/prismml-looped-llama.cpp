import gdb

# Break AFTER enable's tile block: use a watchpoint on the tk16 tensor's
# buffer field. First run to enable entry, get 'this', then locate tk16_all
# offset by scanning the store object for the tk16ptr value logged... simpler:
# parse the tk16ptr from the enable log line at runtime? We can break on the
# ridx tensor_set (store.cpp:1143 has -g1 line info for the TU) - break
# llama-kvq-store.cpp:1143, then this is still in scope there.
gdb.execute("break llama-kvq-store.cpp:1143")
gdb.execute("continue")
f = gdb.selected_frame()
print("line:", end=" ")
try:
    print(gdb.execute("info line", to_string=True).strip())
except Exception:
    pass
# read this
thisv = None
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
print("this =", thisv)
if thisv is not None:
    st = gdb.Value(int(thisv)).cast(gdb.lookup_type("llama_kvq_store").pointer())
    tk = st["tk16_all"]
    print("tk16_all =", tk)
    if int(tk) != 0:
        tkd = tk.dereference()
        print("TK16 buffer=%s data=%s" % (tkd["buffer"], tkd["data"]))
        tv = st["tv16_all"].dereference()
        print("TV16 buffer=%s data=%s" % (tv["buffer"], tv["data"]))
