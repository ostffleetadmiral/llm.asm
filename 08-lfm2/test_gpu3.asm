; ============================================================================
; test_gpu3.asm — first OWN gfx803 compute kernel through the llm.asm GPU path.
;
;   ./test_gpu3
;
; Submits a hand-written GCN shader (dbl: out[i]=in[i]*2, 256 lanes wave64)
; via a PM4 dispatch IB, using the recipe proven on the RX 580:
;   INDIRECT_BUFFER -> prolog BO (buf3 register-init state, verbatim)
;   SET_SH_REG COMPUTE_USER_DATA_2 -> V# descriptor for data BO
;   SET_SH_REG COMPUTE_PGM_LO / PGM_RSRC1/2 / RESOURCE_LIMITS / NUM_THREAD
;   DISPATCH_DIRECT (4,1,1) initiator=0x45
;
; Layout (one 20KB BO, all VAs low-band — proven in ibcraft dispG):
;   0x500000 data (256 dwords)   0x501000 V# SRD   0x502000 shader code
;   0x503000 prolog state        0x504000 dispatch IB
; Verifies data[0..7] == 0,2,4,..,14.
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
%include "kernels/gpu3_data.inc"

path_render: db '/dev/dri/renderD129',0
msg_open:    db 'gpu3: open renderD129 failed',10,0
msg_bo:      db 'gpu3: bo_create failed',10,0
msg_map:     db 'gpu3: bo_map failed',10,0
msg_va:      db 'gpu3: va_map failed',10,0
msg_ctx:     db 'gpu3: ctx_create failed',10,0
msg_sub:     db 'gpu3: submit failed',10,0
msg_wait:    db 'gpu3: wait error',10,0
msg_busy:    db 'gpu3: fence still busy',10,0
msg_got:     db 'gpu3: data[0..7]=',0
msg_pass:    db ' BIT-EXACT — own gfx803 kernel ran',10,0
msg_fail:    db ' FAIL',10,0
hexdig:      db '0123456789abcdef'

BO_VA    equ 0x500000
DATA_VA  equ 0x500000
SRD_VA   equ 0x501000
CODE_VA  equ 0x502000
PRO_VA   equ 0x503000
IB_VA    equ 0x504000
BO_SIZE  equ 0x5000
IB_BYTES equ gpu3_ib_end - gpu3_ib

section .bss
align 16
bo_cpu:     resq 1
bo_handle:  resd 1
fd_save:    resd 1
ctx_save:   resd 1
chkbuf:     resb 64

section .text
_start:
    mov     rdi, path_render
    call    gpu_open
    test    rax, rax
    js      .noopen
    mov     [rel fd_save], eax

    mov     edi, eax
    mov     esi, BO_SIZE
    mov     edx, 2                  ; AMDGPU_GEM_DOMAIN_GTT
    xor     ecx, ecx
    call    gpu_gem_create
    test    rax, rax
    js      .bo_fail
    mov     [rel bo_handle], eax

    mov     edi, [rel fd_save]
    mov     esi, eax
    mov     edx, BO_SIZE
    call    gpu_bo_map
    test    rax, rax
    js      .map_fail
    mov     [rel bo_cpu], rax

    ; --- fill work BO ---
    ; data @0x500000: dwords 0..255
    mov     rdi, rax
    xor     ecx, ecx
    mov     r8d, 256
.dfill:
    mov     [rdi+rcx*4], ecx
    inc     ecx
    dec     r8d
    jnz     .dfill
    ; SRD @0x501000: V# {base_lo, base_hi, num_records, flags}
    mov     dword [rax+0x1000],   DATA_VA          ; base[31:0]
    mov     dword [rax+0x1004],   0                ; base[47:32]|stride
    mov     dword [rax+0x1008],   0x00040000       ; num_records (buf4 clone)
    mov     dword [rax+0x100C],   0x00027FAC       ; format flags (buf4 clone)
    ; shader code @0x502000
    mov     rsi, gpu3_shader
    mov     rdi, rax
    add     rdi, 0x2000
    mov     ecx, (gpu3_prolog - gpu3_shader) / 4
.cop1:
    mov     eax, [rsi]
    mov     [rdi], eax
    add     rsi, 4
    add     rdi, 4
    dec     ecx
    jnz     .cop1
    ; zero rest of code page
    xor     eax, eax
    mov     ecx, (0x1000 - (gpu3_prolog - gpu3_shader)) / 4
.cz1:
    mov     [rdi], eax
    add     rdi, 4
    dec     ecx
    jnz     .cz1
    ; prolog @0x503000
    mov     rax, [rel bo_cpu]
    mov     rsi, gpu3_prolog
    mov     rdi, rax
    add     rdi, 0x3000
    mov     ecx, 104
.cop2:
    mov     eax, [rsi]
    mov     [rdi], eax
    add     rsi, 4
    add     rdi, 4
    dec     ecx
    jnz     .cop2
    ; NOP-fill rest of prolog page (real buf3 tail is 0xffff1000 NOPs)
    mov     eax, 0xFFFF1000
    mov     ecx, (0x1000 - 104*4) / 4
.cz2:
    mov     [rdi], eax
    add     rdi, 4
    dec     ecx
    jnz     .cz2
    ; IB @0x504000
    mov     rax, [rel bo_cpu]
    mov     rsi, gpu3_ib
    mov     rdi, rax
    add     rdi, 0x4000
    mov     ecx, IB_BYTES / 4
.cop3:
    mov     eax, [rsi]
    mov     [rdi], eax
    add     rsi, 4
    add     rdi, 4
    dec     ecx
    jnz     .cop3

    ; --- va_map whole BO at BO_VA (R|W|X = 0xE inside gpu_va_map) ---
    mov     edi, [rel fd_save]
    mov     esi, [rel bo_handle]
    mov     edx, BO_VA
    mov     ecx, BO_SIZE
    call    gpu_va_map
    test    rax, rax
    js      .va_fail

    mov     edi, [rel fd_save]
    call    gpu_ctx_create
    test    rax, rax
    js      .ctx_fail
    mov     [rel ctx_save], eax

    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    mov     edx, IB_VA
    mov     ecx, IB_BYTES
    call    gpu_submit_ib
    test    rax, rax
    js      .sub_fail

    mov     edi, [rel fd_save]
    mov     esi, [rel ctx_save]
    mov     rdx, rax
    mov     ecx, 3000
    call    gpu_wait
    test    rax, rax
    js      .wait_fail
    cmp     rax, 1
    je      .busy

    ; --- verify data[0..7] == 0,2,4,..,14 ---
    mov     rdi, [rel bo_cpu]
    xor     ecx, ecx
    mov     r8d, 8
.vchk:
    mov     eax, [rdi+rcx*4]
    mov     [rel chkbuf+rcx*4], eax
    lea     r9d, [rcx*2]
    cmp     eax, r9d
    jne     .bad
    inc     ecx
    dec     r8d
    jnz     .vchk

    mov     edi, 1
    lea     rsi, [msg_got]
    call    write_cstr
    xor     ecx, ecx
.pl:
    mov     eax, [rel chkbuf+rcx*4]
    push    rcx
    push    rdx
    mov     edi, 1
    call    .print_hex32
    pop     rdx
    pop     rcx
    inc     ecx
    cmp     ecx, 8
    jb      .pl
    mov     edi, 1
    lea     rsi, [msg_pass]
    call    write_cstr
    jmp     .done

.bad:
    mov     edi, 1
    lea     rsi, [msg_got]
    call    write_cstr
    xor     ecx, ecx
.bl:
    mov     eax, [rel chkbuf+rcx*4]
    push    rcx
    push    rdx
    mov     edi, 1
    call    .print_hex32
    pop     rdx
    pop     rcx
    inc     ecx
    cmp     ecx, 8
    jb      .bl
    mov     edi, 1
    lea     rsi, [msg_fail]
    call    write_cstr
    jmp     .done

; print eax as 8 hex digits to fd edi
.print_hex32:
    push    rcx
    push    rdx
    push    r8
    push    r9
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
    lea     rsi, [nibbuf]
    mov     edx, 8
    syscall
    pop     r9
    pop     r8
    pop     rdx
    pop     rcx
    ret

.noopen:
    mov     edi, 1
    lea     rsi, [msg_open]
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

section .bss
nibbuf: resb 8
