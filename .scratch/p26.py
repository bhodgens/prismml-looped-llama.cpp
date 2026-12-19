import gdb

gdb.execute("frame 8")
f = gdb.selected_frame()
try:
    l = f.read_var("l").dereference()
    t = l["t"]
    tk = t["tk16"].dereference()
    tv = t["tv16"].dereference()
    print("TK16 name=%s buffer=%s data=%s" % (tk["name"], tk["buffer"], tk["data"]))
    print("TV16 name=%s buffer=%s data=%s" % (tv["name"], tv["buffer"], tv["data"]))
    print("li =", l["li"])
except Exception as e:
    print("err", str(e)[:200])
