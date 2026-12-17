import gdb

# publish_fit_range frame: walk ALL blocks including function scope via
# block_for_pc on the frame's pc
f = gdb.selected_frame()
pc = f.pc()
try:
    b = gdb.block_for_pc(pc)
except Exception as e:
    print("block err", e)
    b = None

def dump(blk, tag):
    seen = set()
    while blk and not blk.is_static and not blk.is_global:
        try:
            syms = list(blk)
        except Exception:
            syms = []
        for s in syms:
            if s.name in seen:
                continue
            seen.add(s.name)
            try:
                v = s.value(f)
                print("  %s %s = %s" % (tag, s.name, v))
            except Exception:
                pass
        blk = blk.superblock

if b is not None:
    print("function block name:", b.function)
    dump(b, "pf")
