import gdb

# The break at store.cpp:1143 never hit (line info mismatch?). Instead: break
# on ggml_backend_buffer_init_tensor won't help. Watchpoint approach: break on
# enable, find tk16_all by scanning the store object memory for the tk16
# tensor pointer printed in the log (tk16ptr). Read the log line? Can't.
# Direct approach: watch *(&tk16_all) writes is impossible without offset.
# PLAN: break on the SECOND call of ggml_backend_buft_alloc_buffer from enable
# (tv16 buf), then single-step 40 lines? Too brittle.
# Better: hook the moment enable assigns ->buffer: break on
# ggml_backend_buffer_get_base and inspect its 2nd/3rd call, then step until
# the tensor->buffer non-zero... heavy.
# SIMPLEST: finish enable (break + finish), then scan the heap store for the
# tensor whose name is kvq_tk16: we know tk16 tensor ADDRESS only after. But
# ggml_new_tensor allocates from ctx - the ctx buffer. Use a different anchor:
# at enable entry, rdi = this. Search the store object [this, this+20000) for
# a qword P such that P points to a memory with 'kvq_tk16' at P+272. Then read
# P+0xf8 after finish.
gdb.execute("break llama_kvq_store::enable")
gdb.execute("run")
f = gdb.selected_frame()
this_addr = int(gdb.parse_and_eval("$rdi")) & (2**64-1)
print("store this = 0x%x" % this_addr)

def find_tk16(base, span=262144):
    inf = gdb.selected_inferior()
    raw = inf.read_memory(base, span)
    bs = bytes(raw)
    needle = b"kvq_tk16"
    res = []
    off = 0
    while True:
        i = bs.find(needle, off)
        if i < 0:
            break
        # candidate tensor start = i - 272
        cand = base + i - 272
        res.append(cand)
        off = i + 1
    return res

cands = find_tk16(this_addr)
print("tensor candidates (in-store name copies):", [hex(c) for c in cands])
# ALSO: tk16_all member holds a POINTER to the tensor; the name lives IN the
# tensor struct. Scan for pointers in the store pointing to a struct whose
# +272 has the name - that's tk16_all itself. The name-in-struct scan above
# gives tensor addresses; then find store offsets whose value == tensor addr.
inf = gdb.selected_inferior()
bs = bytes(inf.read_memory(this_addr, 262144))
import struct
for c in cands:
    tgt = struct.pack("<Q", c)
    off = bs.find(tgt)
    if off >= 0:
        print("store+%d (0x%x) -> tensor 0x%x" % (off, off, c))
        open("/tmp/tk16_off.txt", "w").write("%d %d %d\n" % (this_addr, off, c))
