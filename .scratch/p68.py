import gdb

f = gdb.selected_frame()
# bp hit is at line 1110 address; rbx holds the store 'this' per disasm
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64 - 1)
inf = gdb.selected_inferior()
print("rbx = 0x%x" % rbx)
tk = int.from_bytes(inf.read_memory(rbx + 0x218, 8), "little")
print("tk16_all = 0x%x" % tk)
