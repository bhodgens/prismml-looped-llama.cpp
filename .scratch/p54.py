import gdb

# The SIGABRT stop consumed the 'run' stop position. The mangled-name break
# did not work either (gdb matched pthread_kill?? weird - actually the break
# resolved to base+0x3a42fc of the WRONG base because 'run' stopped at
# SIGABRT, not at enable - the mangled symbol bp didn't exist then).
# RESET: delete all, run again from scratch after setting the pending bp via
# the mangled name (it will resolve when libllama loads at process start).
gdb.execute("delete")
gdb.execute("start")
# now libllama is loaded
out = gdb.execute("info line llama-kvq-store.cpp:1111", to_string=True).strip()
print(out.splitlines()[0])
# extract address
import re
m = re.search(r"starts at address (0x[0-9a-f]+)", out)
if m:
    addr = int(m.group(1), 16)
    print("assignment line at 0x%x" % addr)
    gdb.execute("break *0x%x" % (addr + 9))  # end of the line = after the store
    gdb.execute("continue")
    inf = gdb.selected_inferior()
    tk = 0x7fff913c07e0
    bs = bytes(inf.read_memory(tk, 0x140))
    i = bs.find(b"kvq_tk16")
    print("name at +%d buffer=0x%x data=0x%x" % (
        i, int.from_bytes(bs[0xf8:0x100], "little"), int.from_bytes(bs[0xd8:0xe0], "little")))
