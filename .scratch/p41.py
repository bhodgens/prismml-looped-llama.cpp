import gdb

# The p40 run: the 'finish' didn't work (enable inlined into caller frame
# resolved weird?) Actually the log shows finish returned to kvq_store_init -
# and the scan found nothing (no kvq_tk16 print). The scan failed because the
# 400MB threshold - the tensor name lives in a small ggml ctx heap block, not
# the big regions. Just read the tk16ptr from the log address: it's stable
# (ASLR off under gdb default? it matched across runs). Read via raw memory.
TK = 0x7fff913c07e0
inf = gdb.selected_inferior()
bs = bytes(inf.read_memory(TK, 0x140))
i = bs.find(b"kvq_tk16")
print("name at +", i)
buf = int.from_bytes(bs[0xf8:0x100], "little")
data = int.from_bytes(bs[0xd8:0xe0], "little")
print("tk16 buffer=0x%x data=0x%x" % (buf, data))
