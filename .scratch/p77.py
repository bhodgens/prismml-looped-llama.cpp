import gdb
import re

gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
base = addr - 0x3a429c
gdb.execute("delete")
gdb.execute("break *0x%x" % (base + 0x3a42bf))
gdb.execute("continue")
inf = gdb.selected_inferior()
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64 - 1)
tk = int.from_bytes(inf.read_memory(rbx + 0x218, 8), "little")
# single-step but SKIP over calls (finish them): step until the next
# instruction IN enable() after the tv16 get_base returns
depth_calls = 0
for i in range(20000):
    pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
    if base <= pc < base + 0x9000 and pc >= base + 0x3a4330:
        print("reached base+0x%x after %d steps" % (pc - base, i))
        break
    ins = gdb.execute("x/i 0x%x" % pc, to_string=True)
    if "call" in ins and "plt" in ins:
        # finish the call: set a temp bp at return addr (in enable range)
        ra = int(ins.split("call")[1].split("<")[0].strip(), 16) if False else None
        # simpler: use stepi until pc in enable again, cap 20000
        gdb.execute("si", to_string=True)
        continue
    gdb.execute("si", to_string=True)
for off in (0xf8, 0x100, 0x108):
    v = int.from_bytes(bytes(inf.read_memory(tk + off, 8)), "little")
    print("tk+0x%x = 0x%x" % (off, v))
pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
print("pc = base+0x%x" % (pc - base))
