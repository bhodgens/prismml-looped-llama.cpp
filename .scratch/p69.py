import gdb
import re

gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
gdb.execute("delete")
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
inf = gdb.selected_inferior()
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64 - 1)
tk = int.from_bytes(inf.read_memory(rbx + 0x218, 8), "little")
print("this=0x%x tk16_all=0x%x" % (rbx, tk))
print("name:", bytes(inf.read_memory(tk + 272, 8)))
base = addr - 0x3a429c
end = base + 0x3a4629
for i in range(300):
    pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
    if pc >= end:
        break
    gdb.execute("si", to_string=True)
for off in (0xf8, 0x100, 0x108):
    v = int.from_bytes(bytes(inf.read_memory(tk + off, 8)), "little")
    print("tk16+0x%x = 0x%x" % (off, v))
gdb.execute("watch *(unsigned long *) %d" % (tk + 0xf8))
gdb.execute("watch *(unsigned long *) %d" % (tk + 0x100))
gdb.execute("continue")
print("WATCH HIT:")
gdb.execute("bt 6")
for off in (0xf8, 0x100, 0x108):
    v = int.from_bytes(bytes(inf.read_memory(tk + off, 8)), "little")
    print("tk16+0x%x = 0x%x" % (off, v))
