; ============================================================================
; test_gpu.asm — smoke test for kernels/gpu.asm bare-metal DRM submit path.
;
;   ./test_gpu
;
; Allocates a dst BO + an IB BO on /dev/dri/renderD129, hand-builds a PM4
; DMA_DATA fill IB (magic -> dst_va), submits via raw DRM ioctls, waits on
; the fence, and verifies the dst BO's first dword through its cpu mapping.
;
; This is the same packet sequence vGPU's ibcraft `writebo` proved on the
; RX 580 — if this prints PASS, the whole submit path works with zero
; libdrm/libc, which is what llm.asm's GPU offload needs.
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

global _start

section .rodata
path_render: db '/dev/dri/renderD129',0
msg_open:    db 'gpu: open renderD129 failed',10,0
msg_skip:    db 'gpu: no render node — SKIP',10,0
msg_bo:      db 'gpu: bo_create failed',10,0
msg_map:     db 'gpu: bo_map failed',10,0
msg_va:      db 'gpu: va_map failed',10,0
msg_ctx:     db 'gpu: ctx_create failed',10,0
msg_sub:     db 'gpu: submit failed',10,0
msg_wait:    db 'gpu: wait error',10,0
msg_busy:    db 'gpu: fence still busy after 3s',10,0
msg_got:     db 'gpu: dst[0]=0x',0
msg_pass:    db ' PASS',10,0
msg_fail:    db ' FAIL',10,0
msg_nl:      db 10,0
hexdig:      db '0123456789abcdef'

; magic written by the DMA_DATA packet
MAGIC equ 0x5AFE0001
DST_VA  equ 0x00200000        ; low GTT band — proven safe (ibcraft OUR_VA_BASE)
IB_VA   equ 0x3E000000        ; IB exec VA — proven safe (ibcraft IB_VA_BASE)
BO_SIZE equ 4096
IB_SIZE equ 4096

section .bss
align 16
dst_cpu:   resq 1
dst_handle: resd 1
ib_cpu:    resq 1
ib_handle: resd 1
fd_save:   resd 1
ctx_save:  resd 1
gotval:   resd 1

section .text
_start:
    ; --- open render node ---
    mov     rdi, path_render
    call    gpu_open
    test    rax, rax
    js      .noopen
    mov     [rel fd_save], eax

    ; --- create + map dst BO ---
    mov     edi, eax
    mov     esi, BO_SIZE
    mov     edx, 2              ; AMDGPU_GEM_DOMAIN_GTT
    xor     ecx, ecx            ; domain_flags = 0
    call    gpu_gem_create
    test    rax, rax
    js      .bo_fail
    mov     [rel dst_handle], eax

    mov     edi, [rel fd_save]
    mov     esi, eax
    mov     edx, BO_SIZE
    call    gpu_bo_map
    test    rax, rax
    js      .map_fail
    mov     [rel dst_cpu], rax
    ; prefill 0xAA so a non-executed write is obvious
    mov     rdi, rax
    mov     ecx, BO_SIZE / 4
    mov     eax, 0xAAAAAAAA
    rep stosd

    ; --- va_map dst at DST_VA (R|W|X = 0xE) ---
    mov     edi, [rel fd_save]
    mov     esi, [rel dst_handle]
    mov     edx, DST_VA
    mov     ecx, BO_SIZE
    call    gpu_va_map
    test    rax, rax
    js      .va_fail

    ; --- create + map IB BO ---
    mov     edi, [rel fd_save]
    mov     esi, IB_SIZE
    mov     edx, 2
    xor     ecx, ecx
    call    gpu_gem_create
    test    rax, rax
    js      .bo_fail
    mov     [rel ib_handle], eax

    mov     edi, [rel fd_save]
    mov     esi, eax
    mov     edx, IB_SIZE
    call    gpu_bo_map
    test    rax, rax
    js      .map_fail
    mov     [rel ib_cpu], rax

    ; --- build DMA_DATA IB (16 dwords) ---
    ; pkt3(0x50,5)=0xC0055000 ; ctrl=SRC_SEL_imm(3)<<30|DST_SEL_mem(0)
    ; body: magic, src_hi=0, dst_lo, dst_hi, byte_count=4
    ; then pkt3(NOP,7)=0xC0071000 + zero pad to 16 dwords
    mov     rdi, [rel ib_cpu]
    mov     dword [rdi],      0xC0055000
    mov     dword [rdi+4],    0xC0000000
    mov     dword [rdi+8],    MAGIC
    mov     dword [rdi+12],   0
    mov     dword [rdi+16],   DST_VA          ; dst lo
    mov     dword [rdi+20],   0               ; dst hi
    mov     dword [rdi+24],   4               ; byte_count
    mov     dword [rdi+28],   0xC0071000      ; NOP header count=7
    xor     eax, eax
    mov     ecx, 8
.zpad:
    mov     [rdi+32+rax*4], eax
    inc     rax
    dec     ecx
    jnz     .zpad

    ; --- va_map IB at IB_VA (needs EXECUTABLE — flags already 0xE) ---
    mov     edi, [rel fd_save]
    mov     esi, [rel ib_handle]
    mov     edx, IB_VA
    mov     ecx, IB_SIZE
    call    gpu_va_map
    test    rax, rax
    js      .va_fail

    ; --- ctx ---
    mov     edi, [rel fd_save]
    call    gpu_ctx_create
    test    rax, rax
    js      .ctx_fail
    mov     [rel ctx_save], eax

    ; --- submit + wait ---
    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    mov     edx, IB_VA
    mov     ecx, 64              ; ib_bytes = 16 dwords * 4
    call    gpu_submit_ib
    test    rax, rax
    js      .sub_fail

    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    mov     rdx, rax             ; fence handle
    mov     ecx, 3000            ; 3s timeout
    call    gpu_wait
    test    rax, rax
    js      .wait_fail
    cmp     rax, 1
    je      .busy

    ; --- verify dst[0] ---
    mov     rdi, [rel dst_cpu]
    mov     eax, [rdi]
    mov     [rel gotval], eax
    cmp     eax, MAGIC
    jne     .bad

    mov     edi, 1
    lea     rsi, [msg_got]
    call    write_cstr
    mov     eax, [rel gotval]
    call    .print_hex32
    mov     edi, 1
    lea     rsi, [msg_pass]
    call    write_cstr
    jmp     .done

.bad:
    mov     edi, 1
    lea     rsi, [msg_got]
    call    write_cstr
    mov     eax, [rel gotval]
    call    .print_hex32
    mov     edi, 1
    lea     rsi, [msg_fail]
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
    movzx   eax, byte [r9+rax]     ; hexdig[nibble]
    mov     [rdx], al
    inc     rdx
    rol     r8d, 4
    loop    .ph
    mov     eax, 1                  ; SYS_write
    mov     edi, 1
    lea     rsi, [nibbuf]
    mov     edx, 8
    syscall
    pop     rdx
    pop     rcx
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
    ; cleanup: free ctx (best effort)
    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    call    gpu_ctx_free
    xor     edi, edi
    call    sys_exit_group

section .bss
nibbuf: resb 8
