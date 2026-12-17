import gdb
import re

# struct layout: type(4)+pad(4)=8, buffer at 8, ne at 16..48, nb 48..80, op 80,
# op_params 84..148, flags 148, src 152..280 (16*8=128 -> 152+128=280),
# view_src 280, view_offs 288, data 296 (0x128), name 304 (0x130)... but we
# measured name at +272 (0x110). So GGML_MAX_SRC=12 in this build: src 152..248,
# view_src 248, view_offs 256, data 264 (0x108), name 272 (0x110). MATCHES the
# measured 0x110 name and the compiler's ->data store at +0x108!
# ->buffer then at offset 8.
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
print("tk16_all = 0x%x" % tk)
base = addr - 0x3a429c
end = base + 0x3a4629
for i in range(300):
    pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
    if pc >= end:
        break
    gdb.execute("si", to_string=True)
print("after line 1111:")
print("  buffer = 0x%x" % int.from_bytes(bytes(inf.read_memory(tk + 8, 8)), "little"))
print("  data   = 0x%x" % int.from_bytes(bytes(inf.read_memory(tk + 0x108, 8)), "little"))
gdb.execute("watch *(unsigned long *) %d" % (tk + 8))
gdb.execute("continue")
print("WATCH HIT on ->buffer:")
gdb.execute("bt 8")
print("  buffer now = 0x%x" % int.from_bytes(bytes(inf.read_memory(tk + 8, 8)), "little"))
