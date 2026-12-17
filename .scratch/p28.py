import gdb

# The 'l' reference is in registers at the tile_upload entry; the -g1 tables
# lost the var location. Read the raw arg register at frame 8's CALLER-saved
# position: instead use frame 9 (older, might still have it) or scan registers
# rdi/rsi style. Simpler: the store is a global-ish singleton? No - read the
# 'this' from frame 9 via the sret... Try: at frame 8 pc line 1384, l is the
# reference param; on SysV it lives in rdi at entry. tile_upload+0 usually keeps
# it. Dump rdi/rsi and try interpreting.
gdb.execute("frame 8")
try:
    rdi = int(gdb.parse_and_eval("$rdi"))
    rsi = int(gdb.parse_and_eval("$rsi"))
    print("rdi=0x%x rsi=0x%x" % (rdi, rsi))
except Exception as e:
    print("reg err", str(e)[:80])

# struct layer: t (tiles) is at some offset; read the tk16 member by trying the
# known layout: scan for a pointer that points to a ggml_tensor named kvq_tk16
import struct
inf = gdb.selected_inferior()
# tk16_all->data base was logged at enable: tk16ptr 0x... ; find via the tensor
# name string in memory is expensive; instead read rdi as layer* and print raw
# fields
if rdi:
    raw = bytes(inf.read_memory(rdi, 256))
    print("layer raw first 64 bytes:", raw[:64].hex())
