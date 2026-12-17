import gdb
import re

# Reconstruct the ->buffer stores: they must be in the block BEFORE
# 0x3a4337 (source order 1110/1111/1112/1113). Look at 0x3a4322-0x3a4337:
# r8 = *(this+0x218) = tk16_all, rdi = *(this+0x220) = tv16_all
#   mov 0x40(%r8),%rax ; mov %rax,0x230(%rbx)   -> tk16_nb2 = tk16_all->nb[2]???
# WAIT: nb[2] is at offset 8+8+4*8=48=0x30? ne[4] at 16..47, nb at 48..79:
# nb[2] = 48 + 16 = 64 = 0x40. YES: 0x40(%r8) = tk16_all->nb[2]!
# So 0x230 = tk16_nb2, 0x238 = tv16_nb2. The ->buffer stores are ELSEWHERE.
# Find them: search the whole enable for stores into (%r15) with r15 = tk16:
# earlier disasm at line 1110 showed: mov %rax,0x108(%r15) with
# r15 = *(rbx+0x218) = tk16_all -> that IS ->data at 0x108.
# So ->buffer = 0x108-8 = 0x100. Search disasm of the whole function for
# ',0x100(' with r15:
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
print("tk=0x%x buft=0x%x" % (tk, buft))
# step until we see tk16->buffer become non-zero: single-step up to 4000
# instructions, checking field at +0x100 every 50 steps
found = False
for i in range(6000):
    gdb.execute("si", to_string=True)
    if i % 20:
        continue
    v = int.from_bytes(bytes(inf.read_memory(tk + 0x100, 8)), "little")
    d = int.from_bytes(bytes(inf.read_memory(tk + 0x108, 8)), "little")
    if v != 0 or d != 0:
        print("step %d: buffer=0x%x data=0x%x" % (i, v, d))
        gdb.execute("bt 3")
        found = True
        break
if not found:
    print("never became non-zero in 6000 steps")
    pc = int(gdb.selected_frame().pc()) & (2**64 - 1)
    print("pc now = 0x%x (base+0x%x)" % (pc, pc - base))
    print(gdb.execute("info line *0x%x" % pc, to_string=True).strip())
