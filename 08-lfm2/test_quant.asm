; ============================================================================
; test_quant.asm — unit test for quantize_q8 + dequant_q6k_row.
;   ./test_quant test_quant.bin
; Bin layout: u64 K | f32 x[K] | i8 xq[K] | f32 xs[K/32] | i32 xsum32[K/32] |
;             i32 xsum16[K/16] | u8 q6row[K*210/256] | f32 q6exp[K]
; actbuf layout: i8 xq[K] | f32 xs[K/32] | i32 xsum32[K/32] | i32 xsum16[K/16]
; Checks exact equality for quantize outputs, abs tol 1e-4 for dequant.
; ============================================================================

bits 64
default rel

%ifndef AVX1
%define AVX1 0
%endif
%include "constants.inc"
%include "isa.inc"

extern sys_openat_ro, sys_close, sys_fstat, sys_mmap_file, sys_munmap
extern sys_write_all, sys_exit_group
extern str_len, write_cstr, write_u64, write_f64_2dp
extern quantize_q8, dequant_q6k_row

global _start

section .rodata
msg_usage: db 'usage: test_quant FILE',10,0
msg_fail:  db 'test_quant: load failed',10,0
msg_q:     db 'quant mismatches=',0
msg_dq:    db ' dequant mismatches=',0
msg_maxd:  db ' max_dq_diff=',0
msg_nl:    db 10,0
msg_pass:  db 'PASS',10,0
msg_chk:   db 'CHK',10,0
msg_bad:   db 'FAIL',10,0
msg_minus: db '-',0
msg_first: db ' first_bad=',0
msg_got:   db ' got=',0
msg_exp:   db ' exp=',0

section .bss
align 32
actbuf:    resb 4096
outbuf:    resb 8192
statbuf:   resb STAT_SIZE
qptrs:     resq 8
qexp_ptr:  resq 1
maxdq:     resd 1

section .text
_start:
    cmp qword [rsp], 2
    jl .usage
    mov rdi, [rsp+16]
    call sys_openat_ro
    test rax, rax
    js .fail
    mov r14, rax                         ; fd
    mov rdi, rax
    mov rsi, statbuf
    call sys_fstat
    mov rdi, [statbuf+STAT_ST_SIZE]
    mov r12, rdi                         ; size
    mov rsi, r14
    call sys_mmap_file
    test rax, rax
    js .fail_fd
    mov r13, rax                         ; base
    mov rbx, [r13]                       ; K
    ; ---- file pointers ----
    lea r15, [r13+8]                     ; x
    lea rbp, [r15+rbx*4]                 ; xq_exp
    mov rax, rbx
    shr rax, 5                           ; nb = K/32
    lea r10, [rbp+rbx]                   ; xs_exp = xq + K
    lea r11, [r10+rax*4]                 ; s32_exp = xs + nb*4
    lea r9,  [r11+rax*4]                 ; s16_exp = s32 + nb*4
    mov rcx, rbx
    shr rcx, 4                           ; K/16
    lea rsi, [r9+rcx*4]                  ; q6row = s16 + (K/16)*4
    mov rcx, rbx
    shr rcx, 8
    imul rcx, rcx, 210                   ; K/256*210
    lea rdi, [rsi+rcx]                   ; q6exp
    ; stash file ptrs in callee-saved regs across calls
    ; r15=x rbp=xq_exp r10=xs_exp r11=s32_exp r9=s16_exp rsi=q6row rdi=q6exp
    ; rdi/rsi are call-clobbered -> save to .bss
    mov [rel qexp_ptr], rdi               ; q6exp
    mov [rel qptrs+8], rsi                 ; q6row
    mov [rel qptrs+16], r10                ; xs_exp
    mov [rel qptrs+24], r11                ; s32_exp
    mov [rel qptrs+32], r9                 ; s16_exp
    ; ---- quantize_q8(x=r15, K=rbx, actbuf) ----
    mov rdi, r15
    mov rsi, rbx
    lea rdx, [rel actbuf]
    call quantize_q8
    ; ---- compare xq: exp=rbp, got=actbuf, n=K ----
    mov rdi, rbp
    lea rsi, [rel actbuf]
    mov rcx, rbx
    call cmp_bytes
    mov [rel qptrs], rax
    ; ---- xs: exp=r10, got=actbuf+K, n=K/32 dwords ----
    mov rax, rbx
    shr rax, 5
    mov rcx, rax
    lea r8, [rel actbuf]
    add r8, rbx                          ; +K -> xs region
    mov rdi, [rel qptrs+16]               ; xs_exp
    mov rsi, r8
    call cmp_dwords
    add [rel qptrs], rax
    ; ---- xsum32: exp=[qptrs+24], got=actbuf+K+nb*4, n=nb ----
    mov rax, rbx
    shr rax, 5
    mov rcx, rax
    lea r8, [rel actbuf]
    add r8, rbx
    lea r8, [r8+rax*4]
    mov rdi, [rel qptrs+24]
    mov rsi, r8
    call cmp_dwords
    add [rel qptrs], rax
    ; ---- xsum16: exp=[qptrs+32], got=+nb*4 more, n=K/16 ----
    mov rax, rbx
    shr rax, 5
    mov rcx, rbx
    shr rcx, 4                           ; K/16
    lea r8, [rel actbuf]
    add r8, rbx
    mov rdx, rbx
    shr rdx, 5
    lea r8, [r8+rdx*4]
    lea r8, [r8+rdx*4]
    mov rdi, [rel qptrs+32]
    mov rsi, r8
    call cmp_dwords
    add [rel qptrs], rax
    ; ---- dequant_q6k_row(q6row, K, outbuf) ----
    mov rdi, [rel qptrs+8]
    mov rsi, rbx
    lea rdx, [rel outbuf]
    call dequant_q6k_row
    ; ---- float compare vs q6exp ----
    xor ebx, ebx                         ; i
    mov dword [rel maxdq], 0
    xor r15d, r15d                       ; dq mismatch count
    mov rbp, [rel qexp_ptr]
.dq:
    cmp rbx, [r13]
    jae .report
    vmovss xmm0, [rel outbuf+rbx*4]
    vmovss xmm1, [rbp+rbx*4]
    vsubss xmm2, xmm0, xmm1
    vandps xmm2, xmm2, [rel abs_mask]
    vmovss xmm3, [rel maxdq]
    vmaxss xmm3, xmm3, xmm2
    vmovss [rel maxdq], xmm3
    vmovss xmm3, [rel dq_thresh]
    vcomiss xmm2, xmm3
    jbe .dok
    inc r15d
    ; debug: print first mismatch index + values
    cmp r15d, 1
    jne .dok
    mov edi, 1
    lea rsi, [msg_first]
    call write_cstr
    mov rsi, rbx
    call write_u64
    mov edi, 1
    lea rsi, [msg_got]
    call write_cstr
    mov eax, [rel outbuf+rbx*4]
    mov esi, eax                        ; write_u64(fd=rdi, val=rsi)
    mov edi, 1
    call write_u64
    mov edi, 1
    lea rsi, [msg_exp]
    call write_cstr
    mov eax, [rbp+rbx*4]
    mov esi, eax
    mov edi, 1
    call write_u64
    mov edi, 1
    lea rsi, [msg_nl]
    call write_cstr
.dok:
    inc rbx
    jmp .dq

.report:
    mov edi, 1
    lea rsi, [msg_q]
    call write_cstr
    mov rsi, [rel qptrs]
    call write_u64
    mov edi, 1
    lea rsi, [msg_dq]
    call write_cstr
    mov rsi, r15
    call write_u64
    mov edi, 1
    lea rsi, [msg_maxd]
    call write_cstr
    vmovss xmm0, [rel maxdq]
    call print_f32
    mov edi, 1
    lea rsi, [msg_nl]
    call write_cstr
    cmp qword [rel qptrs], 0
    jne .bad
    test r15, r15
    jnz .bad
    mov edi, 1
    lea rsi, [msg_pass]
    call write_cstr
    xor edi, edi
    jmp .exit
.bad:
    mov edi, 1
    lea rsi, [msg_bad]
    call write_cstr
    mov edi, 1
    call sys_exit_group
.exit:
    mov rdi, r13
    mov rsi, r12
    call sys_munmap
    mov rdi, r14
    call sys_close
    xor edi, edi
    call sys_exit_group
.usage:
    mov edi, 1
    lea rsi, [msg_usage]
    call write_cstr
    mov edi, 1
    call sys_exit_group
.fail_fd:
    mov rdi, r14
    call sys_close
.fail:
    mov edi, 1
    lea rsi, [msg_fail]
    call write_cstr
    mov edi, 1
    call sys_exit_group

; cmp_bytes(rdi=exp, rsi=got, rcx=n) -> rax = mismatch count
cmp_bytes:
    xor eax, eax
.lp:
    test rcx, rcx
    jz .done
    movzx r8d, byte [rdi]
    movzx r9d, byte [rsi]
    cmp r8d, r9d
    je .eq
    inc eax
.eq:
    inc rdi
    inc rsi
    dec rcx
    jmp .lp
.done:
    ret

; cmp_dwords(rdi=exp, rsi=got, rcx=n) -> rax = mismatch count
cmp_dwords:
    xor eax, eax
.lp:
    test rcx, rcx
    jz .done
    mov r8d, [rdi]
    cmp r8d, [rsi]
    je .eq
    inc eax
.eq:
    add rdi, 4
    add rsi, 4
    dec rcx
    jmp .lp
.done:
    ret

print_f32:
    push rax
    vmovaps xmm1, xmm0
    vandps xmm1, xmm1, [rel abs_mask]
    vmovmskps eax, xmm0
    test eax, 1
    jz .pos
    mov edi, 1
    lea rsi, [msg_minus]
    call write_cstr
.pos:
    vcvtss2sd xmm0, xmm1
    mov edi, 1
    call write_f64_2dp
    pop rax
    ret

section .rodata
align 16
abs_mask:  dd 0x7fffffff, 0, 0x7fffffff, 0
dq_thresh: dd 0x38d1b717                  ; 0.0001f
