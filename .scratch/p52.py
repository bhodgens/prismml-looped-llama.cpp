import gdb

# Use the known enable symbol directly instead of a resolved bp: read the
# runtime address of llama_kvq_store::enable from the msymbol table.
m = None
for sal in gdb.execute("info line llama-kvq-store.cpp:883", to_string=True).splitlines():
    pass
# simpler: break via the minimal symbol name
gdb.execute("break _ZN15llama_kvq_store6enableERK16llama_kvq_paramsRK14llama_kv_cache")
gdb.execute("run")
f = gdb.selected_frame()
pc = int(f.pc()) & (2**64-1)
s = gdb.execute("info symbol 0x%x" % pc, to_string=True).strip()
print("sym:", s)
try:
    off = int(s.split("+")[1].split(" ")[0])
except Exception:
    off = 0
base = pc - off
print("libllama base = 0x%x" % base)
gdb.execute("delete")
gdb.execute("break *0x%x" % (base + 0x3a42fc))
gdb.execute("continue")
inf = gdb.selected_inferior()
tk = 0x7fff913c07e0
bs = bytes(inf.read_memory(tk, 0x140))
i = bs.find(b"kvq_tk16")
print("name at +%d buffer=0x%x data=0x%x" % (
    i, int.from_bytes(bs[0xf8:0x100], "little"), int.from_bytes(bs[0xd8:0xe0], "little")))
