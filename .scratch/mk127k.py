import sys
src = open("/tmp/gh109-prompt-31k.txt").read().rstrip("\n")
chunk = src[:9000]  # ~1500 tokens per line (6 B/token measured)
lines = 84  # 84 x 1500 = 126000 tokens target
out = ("\n".join([chunk] * lines))
cut = 127000 * 6 - 1000  # aim just under 127k tokens so prompt+256 fits in 131072
open("/tmp/gh67-prompt-127k.txt", "w").write(out[:cut] + "\n")
print("bytes:", len(out[:cut]) + 1)
