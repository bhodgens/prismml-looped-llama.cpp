import gdb

f = gdb.selected_frame()
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64 - 1)
inf = gdb.selected_inferior()
tk = int.from_bytes(inf.read_memory(rbx + 0x218, 8), "little")
print("tk16_all (store member) = 0x%x" % tk)
bs = bytes(inf.read_memory(tk + 272, 12))
print("name check:", bs[:8])
# step until line 1112 address
base = int(gdb.parse_and_eval("$pc")) & (2**64 - 1)
base = base - 0x3a429c
end = base + 0x3a4629
for i in range(300):
    pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
    if pc >= end:
        break
    gdb.execute("si", to_string=True)
for off in (0xf8, 0x100, 0x108):
    v = int.from_bytes(bytes(inf.read_memory(tk + off, 8)), "little")
    print("tk16+0x%x = 0x%x" % (off, v))
