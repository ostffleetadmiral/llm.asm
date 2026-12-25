; captured RADV gfx8 dispatch blobs (vGPU radv-double-hw)
; manifest.txt order; sizes page-aligned

global cap_tab, cap_tab_end, cap_ib

section .rodata
cap_b0: incbin "gpu_cap/buf0.bin"
cap_b1: incbin "gpu_cap/buf1.bin"
cap_b2: incbin "gpu_cap/buf2.bin"
cap_b3: incbin "gpu_cap/buf3.bin"
cap_b4: incbin "gpu_cap/buf4.bin"
cap_b5: incbin "gpu_cap/buf5.bin"
cap_b6: incbin "gpu_cap/buf6.bin"
cap_b7: incbin "gpu_cap/buf7.bin"
cap_b8: incbin "gpu_cap/buf8.bin"
cap_b9: incbin "gpu_cap/buf9.bin"
cap_ib: incbin "gpu_cap/ib.bin"

section .data
cap_tab:
    dq 0x100000000, cap_b0, 4096
    dq 0x200000, cap_b1, 262144
    dq 0x100080000, cap_b2, 81920
    dq 0x100015000, cap_b3, 4096
    dq 0x240000, cap_b4, 4096
    dq 0x100001000, cap_b5, 81920
    dq 0x241000, cap_b6, 16384
    dq 0x100016000, cap_b7, 81920
    dq 0x10002a000, cap_b8, 81920
    dq 0x10003e000, cap_b9, 81920
cap_tab_end:
