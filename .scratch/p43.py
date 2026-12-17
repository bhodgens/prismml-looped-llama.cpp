import gdb

# Line-1141 didn't resolve; gdb placed it at 1139 anyway. So breakpoints near
# the tile block: the log line 1132 lives between 1128 and 1134 - use a
# WATCHPOINT on the tk16 buffer field instead: the tensor address is stable
# across runs under gdb (tk16ptr 0x7fff913c07e0 appears in all logs). But the
# tensor is allocated DURING enable; watch *0x7fff913c07e0+0xf8 can't be set
# before allocation (unmapped). So: break at the (already working) 1139 stop,
# then 'until' won't pass the loop. Use rbreak on tile_upload? It only runs at
# publish. The simplest deterministic marker AFTER the tile block: break on
# llama_kvq_store::reset_resident (called at line ~1049 AFTER the tile block
# per code order? check: reset_resident loop is at ~1049 which is BEFORE
# tile block at 1064..1137? No: the tile block is 1064-1137, reset_resident
# loop at 1049 is before. The ridx upload at 1143 is after. ggml_backend_
# tensor_set breaks many times; use a condition: break on the FILE:LINE of
# the log_info line 1132.
gdb.execute("break llama-kvq-store.cpp:1132")
gdb.execute("continue")
f = gdb.selected_frame()
print("stopped at", gdb.execute("info line *0x%x" % (int(f.pc()) & (2**64-1)), to_string=True).strip())
TK = 0x7fff913c07e0
inf = gdb.selected_inferior()
bs = bytes(inf.read_memory(TK, 0x140))
i = bs.find(b"kvq_tk16")
print("name at +", i)
if i >= 0:
    buf = int.from_bytes(bs[0xf8:0x100], "little")
    data = int.from_bytes(bs[0xd8:0xe0], "little")
    print("tk16 buffer=0x%x data=0x%x" % (buf, data))
