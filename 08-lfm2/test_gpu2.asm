; ============================================================================
; test_gpu2.asm — replay the captured RADV gfx8 compute dispatch on the
; RX 580 through kernels/gpu.asm (raw DRM ioctls, no libdrm).
;
;   ./test_gpu2
;
; Uploads the 10 captured buffers at their original GPU VAs, submits the
; captured 2KB chain IB (prolog INDIRECT_BUFFER + SET_SH_REG + DISPATCH_DIRECT
; of the "double" shader: out[i] = in[i]*2 over 256 lanes), waits, and
; verifies buf@0x100080000 dwords [0..256) == 2*i.
;
; This is the same submission vGPU's `ibcraft replay` proved bit-exact —
; here it runs from a static NASM binary with zero libc.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "isa.inc"

extern sys_write_all, sys_exit_group
extern str_len, write_cstr, write_u64
extern gpu_open
extern gpu_gem_create, gpu_bo_map
extern gpu_va_map, gpu_ctx_create, gpu_ctx_free
extern gpu_submit_ib, gpu_wait
extern cap_tab, cap_tab_end, cap_ib

global _start

section .rodata
path_render: db '/dev/dri/renderD129',0
msg_skip:    db 'gpu2: no render node — SKIP',10,0
msg_bo:      db 'gpu2: bo_create failed',10,0
msg_map:     db 'gpu2: bo_map failed',10,0
msg_va:      db 'gpu2: va_map failed',10,0
msg_ctx:     db 'gpu2: ctx_create failed',10,0
msg_sub:     db 'gpu2: submit failed',10,0
msg_wait:    db 'gpu2: wait error',10,0
msg_busy:    db 'gpu2: fence still busy after 3s',10,0
msg_mismatch:db 'gpu2: dispatch ran, ',0
msg_wrong:   db ' dwords wrong; head=',0
msg_pass:    db 'gpu2: BIT-EXACT — captured gfx8 dispatch executed',10,0
msg_fail:    db 'gpu2: FAIL',10,0
msg_nl:      db 10,0

IB_VA    equ 0x3E000000
IB_BYTES equ 2048
CHK_VA64 equ 0x100080000
CHK_N    equ 256

section .bss
align 16
fd_save:    resd 1
ctx_save:   resd 1
check_ptr:  resq 1
wrong_cnt:  resq 1

section .text
_start:
    ; --- open ---
    mov     rdi, path_render
    call    gpu_open
    test    rax, rax
    js      .noopen
    mov     [rel fd_save], eax
    mov     edi, eax
    call    gpu_ctx_create
    test    rax, rax
    js      .ctx_fail
    mov     [rel ctx_save], eax

    ; --- upload each captured buffer ---
    ; loop vars in r12-r14 (bo_map clobbers r8-r10)
    lea     rbx, [cap_tab]
.up_loop:
    cmp     rbx, cap_tab_end
    jae     .up_done
    mov     r12, [rbx]           ; va
    mov     r13, [rbx+8]         ; src blob
    mov     r14, [rbx+16]        ; size
    ; gem_create(size, GTT, 0)
    mov     edi, [rel fd_save]
    mov     rsi, r14
    mov     edx, 2
    xor     ecx, ecx
    call    gpu_gem_create
    test    rax, rax
    js      .bo_fail
    mov     [rel cur_handle], eax
    ; bo_map(handle, size) -> cpu
    mov     edi, [rel fd_save]
    mov     esi, eax
    mov     rdx, r14
    call    gpu_bo_map
    test    rax, rax
    js      .map_fail
    mov     [rel cur_cpu], rax
    ; memcpy cpu <- blob, size
    mov     rdi, rax
    mov     rsi, r13
    mov     rcx, r14
    call    .cap_copy
    ; va_map(handle, va, size)
    mov     edi, [rel fd_save]
    mov     esi, [rel cur_handle]
    mov     rdx, r12
    mov     rcx, r14
    call    gpu_va_map
    test    rax, rax
    js      .va_fail
    ; remember check buffer cpu ptr
    mov     rax, CHK_VA64
    cmp     r12, rax
    jne     .not_chk
    mov     rax, [rel cur_cpu]
    mov     [rel check_ptr], rax
.not_chk:
    add     rbx, 24
    jmp     .up_loop
.up_done:

    ; --- IB BO ---
    mov     edi, [rel fd_save]
    mov     esi, 4096
    mov     edx, 2
    xor     ecx, ecx
    call    gpu_gem_create
    test    rax, rax
    js      .bo_fail
    mov     [rel ib_handle], eax
    mov     edi, [rel fd_save]
    mov     esi, eax
    mov     edx, 4096
    call    gpu_bo_map
    test    rax, rax
    js      .map_fail
    mov     [rel ib_cpu], rax
    ; copy ib.bin (2048B) — rest of BO already zeroed by kernel
    mov     rdi, rax
    lea     rsi, [cap_ib]
    mov     ecx, IB_BYTES
    call    .cap_copy
    ; va_map IB
    mov     edi, [rel fd_save]
    mov     esi, [rel ib_handle]
    mov     edx, IB_VA
    mov     ecx, 4096
    call    gpu_va_map
    test    rax, rax
    js      .va_fail

    ; --- submit + wait ---
    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    mov     edx, IB_VA
    mov     ecx, IB_BYTES
    call    gpu_submit_ib
    test    rax, rax
    js      .sub_fail
    mov     [rel fence], rax
    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    mov     rdx, [rel fence]
    mov     ecx, 3000
    call    gpu_wait
    test    rax, rax
    js      .wait_fail
    cmp     rax, 1
    je      .busy

    ; --- verify check buffer: dword[i] == 2*i for i < 256 ---
    mov     rdi, [rel check_ptr]
    xor     rbx, rbx               ; i
    xor     r12, r12               ; wrong count
.vloop:
    cmp     rbx, CHK_N
    jae     .vdone
    mov     eax, [rdi+rbx*4]
    mov     edx, ebx
    add     edx, edx               ; 2*i
    cmp     eax, edx
    je      .vok
    inc     r12
.vok:
    inc     rbx
    jmp     .vloop
.vdone:
    mov     [rel wrong_cnt], r12
    test    r12, r12
    jnz     .vbad
    mov     edi, 1
    lea     rsi, [msg_pass]
    call    write_cstr
    jmp     .done
.vbad:
    mov     edi, 1
    lea     rsi, [msg_mismatch]
    call    write_cstr
    mov     rsi, r12
    call    write_u64
    mov     edi, 1
    lea     rsi, [msg_wrong]
    call    write_cstr
    ; print head dword[1] (should be 2)
    mov     rdi, [rel check_ptr]
    mov     eax, [rdi+4]
    call    .print_hex32
    mov     edi, 1
    lea     rsi, [msg_nl]
    call    write_cstr
    jmp     .done

; print eax as 8 hex digits to fd 1
.print_hex32:
    push    rcx
    push    rdx
    mov     r8d, eax
    mov     ecx, 8
    lea     rdx, [nibbuf]
    lea     r9,  [hexdig]
.ph:
    mov     eax, r8d
    shr     eax, 28
    movzx   eax, byte [r9+rax]
    mov     [rdx], al
    inc     rdx
    rol     r8d, 4
    loop    .ph
    mov     eax, 1
    mov     edi, 1
    lea     rsi, [nibbuf]
    mov     edx, 8
    syscall
    pop     rdx
    pop     rcx
    ret

; .cap_copy(dst rdi, src rsi, n rcx) — rep movsb
.cap_copy:
    mov     r8, rcx
    rep movsb
    ret

.noopen:
    mov     edi, 1
    lea     rsi, [msg_skip]
    call    write_cstr
    xor     edi, edi
    call    sys_exit_group
.bo_fail:
    mov     edi, 1
    lea     rsi, [msg_bo]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.map_fail:
    mov     edi, 1
    lea     rsi, [msg_map]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.va_fail:
    mov     edi, 1
    lea     rsi, [msg_va]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.ctx_fail:
    mov     edi, 1
    lea     rsi, [msg_ctx]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.sub_fail:
    mov     edi, 1
    lea     rsi, [msg_sub]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.wait_fail:
    mov     edi, 1
    lea     rsi, [msg_wait]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group
.busy:
    mov     edi, 1
    lea     rsi, [msg_busy]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.done:
    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    call    gpu_ctx_free
    xor     edi, edi
    call    sys_exit_group

section .rodata
hexdig: db '0123456789abcdef'

section .bss
cur_handle: resd 1
cur_cpu:    resq 1
ib_handle:  resd 1
ib_cpu:     resq 1
fence:      resq 1
nibbuf:     resb 8
