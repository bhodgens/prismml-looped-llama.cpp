import gdb
import re

# At line-1109 (the SECOND get_base call for tv16): tk16->data set, ->buffer
# store follows. Step and watch for buffer field at +0x100.
gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
base = addr - 0x3a429c
gdb.execute("delete")
gdb.execute("break *0x%x" % (base + 0x3a42bf))  # right after the 2nd get_base
gdb.execute("continue")
inf = gdb.selected_inferior()
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64 - 1)
tk = int.from_bytes(inf.read_memory(rbx + 0x218, 8), "little")
print("tk=0x%x" % tk)
# step until pc reaches base+0x3a4330 (well past all four assignments)
found_buf = None
for i in range(200):
    pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
    if pc >= base + 0x3a4330:
        break
    gdb.execute("si", to_string=True)
for off in (0xf8, 0x100):
    v = int.from_bytes(bytes(inf.read_memory(tk + off, 8)), "little")
    print("tk+0x%x = 0x%x" % (off, v))
pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
print("pc = base+0x%x" % (pc - base))
print(gdb.execute("info line *0x%x" % pc, to_string=True).strip()[:120])
