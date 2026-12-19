import gdb
import re

# FINAL probe: at the line-1110 bp, capture the get_base RETURN VALUE (rax)
# and the buffer pointer argument. Then step past line 1111 and read the
# tensor fields via the CORRECT offsets (buffer=8, data=0x108).
# Also read buf_tiles.get() = *(this+0x200) at the bp.
gdb.execute("start")
out = gdb.execute("info line llama-kvq-store.cpp:1110", to_string=True)
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
addr = int(m.group(1), 16)
base = addr - 0x3a429c
gdb.execute("delete")
gdb.execute("break *0x%x" % addr)
gdb.execute("continue")
inf = gdb.selected_inferior()
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64 - 1)
tk = int.from_bytes(inf.read_memory(rbx + 0x218, 8), "little")
buft = int.from_bytes(inf.read_memory(rbx + 0x200, 8), "little")
print("this=0x%x tk16=0x%x buf_tiles.get()=0x%x" % (rbx, tk, buft))
# step over line 1110 (the get_base call + store): continue to line 1111's
# end (base+0x3a42fc is the test after the malloc-delete; line 1111 assignment
# happens somewhere later - actually 1111 compiled AFTER the memset? The /s
# interleave showed 1111 at 0x3a42f3 'test rdi' (the malloc null check).
# The ->buffer store: search disasm for 'mov %r??,0x8(%r15)' after 0x3a42fc.
d = gdb.execute("disassemble 0x%x,0x%x+0x340" % (base + 0x3a42f3, base + 0x3a42f3), to_string=True)
for line in d.splitlines():
    if ",0x8(" in line or ",0x108(" in line or ",0x10(" in line:
        print("STORE:", line.strip())
