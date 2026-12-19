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
d = gdb.execute("disassemble 0x%x,0x%x+0x340" % (base + 0x3a42f3, base + 0x3a42f3),
                to_string=True)
stores = [l.strip() for l in d.splitlines()
          if re.search(r"mov\s+%r\w+,(?:0x8|0x108|0x10)\(", l)]
print("STORES FOUND:", len(stores))
for s in stores[:6]:
    print(" ", s)
