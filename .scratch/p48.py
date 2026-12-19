import gdb

# HW watchpoint on tk16->buffer (tk16 = 0x7fff913c07e0, ->buffer at +0xf8).
# Set AFTER enable assignment. Breakpoint 1138 fires inside the tile block
# right after the assignments. Then watch, continue, and see who writes 0.
gdb.execute("break llama-kvq-store.cpp:1138")
gdb.execute("run")
inf = gdb.selected_inferior()
tk = 0x7fff913c07e0
bs = bytes(inf.read_memory(tk, 0x140))
i = bs.find(b"kvq_tk16")
print("name at +%d, buffer=0x%x data=0x%x at bp" % (
    i, int.from_bytes(bs[0xf8:0x100], "little"), int.from_bytes(bs[0xd8:0xe0], "little")))
gdb.execute("watch *(unsigned long *) %d" % (tk + 0xf8))
gdb.execute("continue")
print("WATCH FIRED:")
gdb.execute("bt 6")
gdb.execute("info locals")
