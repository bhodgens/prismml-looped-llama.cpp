import gdb

# Breakpoint at line 1139 is 'if (cap16 == 0)' - hits EARLY (before the tile
# block assigns ->buffer). The tk16 tensor is created later in the block. At
# this early stop the tensor doesn't exist yet -> data/buf 0 is expected.
# Instead: break at line 1141 (the ridx upload, AFTER the tile block) or use
# the tile log line: break on the LLAMA_LOG of f16 tiles - use line 1132.
gdb.execute("break llama-kvq-store.cpp:1139")
gdb.execute("continue")
f = gdb.selected_frame()
line = gdb.execute("info line *0x" + str(f.pc()), to_string=True)
print("at:", line.strip())
TK = 0x7fff913c07e0
inf = gdb.selected_inferior()
try:
    bs = bytes(inf.read_memory(TK, 0x140))
    i = bs.find(b"kvq_tk16")
    print("name at +", i)
    if i >= 0:
        buf = int.from_bytes(bs[0xf8:0x100], "little")
        data = int.from_bytes(bs[0xd8:0xe0], "little")
        print("tk16 buffer=0x%x data=0x%x" % (buf, data))
    else:
        print("tensor not yet allocated at this stop")
except Exception as e:
    print("read err", str(e)[:120])
