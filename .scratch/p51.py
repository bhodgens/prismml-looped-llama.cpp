import gdb

# The libllama.so line table is current (p48b ran the whole process; bp 1138
# landed at pthread_kill because "break llama-kvq-store.cpp:1138" was set as
# PENDING (gdb didn't load libllama yet at parse time) and resolved to the
# FIRST matching... whatever. Use the explicit address: line 1111 (->buffer
# assignment for tk16) at libllama base+0x3a42f3. Get the runtime base of
# libllama.so by breaking on enable() symbol, then set the address bp
# relative. Plan: break llama_kvq_store::enable (symbol), run, compute base,
# delete that bp, set bp at base+0x3a42fc (line 1111 end), continue, and read
# tk16 buffer + buf_tiles.get().
gdb.execute("break llama_kvq_store::enable")
gdb.execute("run")
f = gdb.selected_frame()
sym_pc = int(f.pc()) & (2**64-1)
# entry pc of enable from the file cmd: +0? Use info line 883? Simply: base =
# sym_pc - (offset of enable entry). enable entry = from nm: get via 'info
# symbol'.
s = gdb.execute("info symbol 0x%x" % sym_pc, to_string=True).strip()
print("sym:", s)
# parse the +offset
off = int(s.split("+")[1].split(" ")[0])
base = sym_pc - off
print("libllama base = 0x%x" % base)
gdb.execute("delete")
gdb.execute("break *0x%x" % (base + 0x3a42fc))  # after ->buffer = buf_tiles
gdb.execute("continue")
inf = gdb.selected_inferior()
tk = 0x7fff913c07e0
bs = bytes(inf.read_memory(tk, 0x140))
i = bs.find(b"kvq_tk16")
print("name at +%d buffer=0x%x data=0x%x" % (
    i, int.from_bytes(bs[0xf8:0x100], "little"), int.from_bytes(bs[0xd8:0xe0], "little")))
