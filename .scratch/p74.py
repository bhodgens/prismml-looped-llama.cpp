import gdb
import re

gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
base = addr - 0x3a429c
gdb.execute("delete")
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
# continue to the JE target (0x3a43f6): the tk16 buffer store path may be
# there; first disassemble from base+0x3a43f6 to +0x3a4500
d = gdb.execute("disassemble /s 0x%x,0x%x" % (base + 0x3a43f6, base + 0x3a4520),
                to_string=True)
print(d[:3500])
