import gdb

# bp at line 1111 END landed on memset (line 1123 region) - the line table is
# compressed. Use a watchpoint now: we are stopped just after/before the
# memset - close to the assignment. Set the watchpoint on tk16+0xf8 HERE
# (tensor exists), continue, and report the first write and its backtrace.
inf = gdb.selected_inferior()
tk = 0x7fff913c07e0
gdb.execute("delete")
gdb.execute("watch *(unsigned long *) %d" % (tk + 0xf8))
gdb.execute("continue")
print("WATCH HIT:")
gdb.execute("bt 6")
try:
    bs = bytes(inf.read_memory(tk, 0x140))
    print("buffer now=0x%x" % int.from_bytes(bs[0xf8:0x100], "little"))
except Exception as e:
    print("read err", str(e)[:80])
