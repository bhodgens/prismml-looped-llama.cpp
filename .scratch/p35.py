import gdb

# prologue: rdi -> rbx (+34). The buffer load is at +27: mov 0xf8(%rdi),%rax
# i.e. tensor->buffer is at offset 0xf8. At the abort, rbx still holds tensor.
gdb.execute("frame 6")
rbx = int(gdb.parse_and_eval("$rbx")) & (2**64-1)
print("tensor ptr = 0x%x" % rbx)
inf = gdb.selected_inferior()
buf = int.from_bytes(inf.read_memory(rbx + 0xf8, 8), "little")
data = int.from_bytes(inf.read_memory(rbx + 0xe8, 8), "little")
print("tensor->buffer = 0x%x  tensor->data = 0x%x" % (buf, data))
# name at offset? print 64 bytes around the name field for identification:
# try common ggml_tensor: view_src offset ~0xf0? just dump some qwords
raw = inf.read_memory(rbx, 0x140)
vals = int.from_bytes(raw, "little")
# find a name: the struct has char name[64] at some offset; scan for 'kvq'
bs = bytes(raw)
idx = bs.find(b"kvq")
print("name marker at offset", idx, bs[idx:idx+20] if idx >= 0 else "")
