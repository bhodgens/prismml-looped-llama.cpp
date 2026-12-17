import gdb

# The staging block: r12 = 0x7ffad17a8010 = tiles_stage.get()+16? A malloc
# pointer with +0x10 header offset (0x...010 suggests chunk start +16).
# The mapping ends at 0x7ffae0000000 but the malloc should extend to
# 0x7ffaee856010. Verify the mapping list around stage: is there a SECOND
# rw-p covering 0x7ffae0000000+? From p85 the next mapping after
# 0x7ffac2f51000-0x7ffae0000000 rw-p is ---p. So the upper 243MB of staging
# is NOT mapped. But malloc succeeded... unless malloc placed the 487MB chunk
# ELSEWHERE and 0x7ffad17a8010 is only 232MB into... no.
# KEY INSIGHT CHECK: staging malloc size = 2*tk_all = 487251968 bytes.
# Is the region 0x7ffac2f51000..0x7ffae0000000 = 0x1d0af000 = 487251968 - 4096?
0x1d0af000 == 487251968 + 16 - 4096  # placeholder
print(hex(0x1d0af000), 0x1d0af000, 487251968)
diff = 487251968 - 0x1d0af000
print("mapping smaller by", diff)
