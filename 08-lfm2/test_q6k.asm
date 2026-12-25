; ============================================================================
; test_q6k.asm — unit test for gguf_q6k_gemv against a generated vector.
;   ./test_q6k test_q6k.bin
; Bin layout: u64 K, u64 M | W[M*rowbytes] | f32 x[K] | i8 xq[K] |
;              f32 xs[K/32] | i32 xsum16[K/16] | f32 y[M]
; Prints per-row got/expected and max abs diff; exit 0 if all < 0.001.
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
extern gguf_q6k_gemv

global _start

section .rodata
msg_usage: db 'usage: test_q6k FILE',10,0
msg_fail:  db 'test_q6k: load failed',10,0
msg_row:   db 'row ',0
msg_got:   db ' got=',0
msg_exp:   db ' exp=',0
msg_diff:  db ' diff=',0
msg_max:   db 'max_diff=',0
msg_pass:  db 'PASS',10,0
msg_bad:   db 'FAIL',10,0
msg_minus: db '-',0
nl:        db 10,0

section .bss
y_out:     resb 4096
yexp_ptr:  resq 1
max_diff:  resd 1
statbuf:   resb STAT_SIZE

section .text
_start:
    cmp qword [rsp], 2
    jl .usage
    mov rdi, [rsp+16]                ; argv[1]
    call sys_openat_ro
    test rax, rax
    js .fail
    mov r14, rax                     ; fd
    mov rdi, rax
    mov rsi, statbuf
    call sys_fstat
    mov rdi, [statbuf+STAT_ST_SIZE]
    mov r12, rdi                     ; size
    mov rsi, r14
    call sys_mmap_file
    test rax, rax
    js .fail_fd
    mov r13, rax                     ; base
    mov rbx, [r13]                   ; K
    mov rbp, [r13+8]                 ; M
    mov rax, rbx
    shr rax, 7
    imul rax, rax, 105
    mov r15, rax                     ; row_bytes
    lea rdi, [r13+16]                ; W
    mov rax, r15
    imul rax, rbp
    lea rsi, [rdi+rax]               ; x (f32[K])
    lea rcx, [rsi+rbx*4]             ; xq
    lea r8, [rcx+rbx]                ; xs = xq + K bytes
    mov rax, rbx
    shr rax, 5                       ; K/32
    lea r9, [r8+rax*4]               ; xsum16 = xs + (K/32)*4
    mov rax, rbx
    shr rax, 2                       ; K/4 bytes = K/16 i32
    lea r10, [r9+rax]                ; yexp = xsum16 + (K/16)*4
    mov [rel yexp_ptr], r10          ; r10 is caller-saved; gemv clobbers it
    ; gemv(W=rdi, K=rsi, M=rdx, xq=rcx, xs=r8, xsum=r9, y=[stack])
    mov rsi, rbx                     ; K
    mov rdx, rbp                     ; M
    sub rsp, 8
    lea rax, [rel y_out]
    mov [rsp], rax
    call gguf_q6k_gemv
    add rsp, 8
    ; debug: dump y_out f32 bits as u64 pairs
    xor ebx, ebx
.dbg:
    cmp ebx, 4
    jae .cmp_setup
    mov rsi, [rel y_out+rbx*8]
    mov edi, 1
    call write_u64
    mov edi, 1
    lea rsi, [nl]
    call write_cstr
    add ebx, 1
    jmp .dbg
.cmp_setup:
    mov r10, [rel yexp_ptr]
    pxor xmm0, xmm0
    movss [rel max_diff], xmm0
    xor ebx, ebx                     ; row idx
.cmp_row:
    cmp rbx, rbp
    jae .done
    vmovss xmm1, [rel y_out+rbx*4]   ; got
    vmovss xmm2, [r10+rbx*4]         ; exp
    vsubss xmm3, xmm1, xmm2
    vandps xmm3, xmm3, [rel abs_mask]
    vmovss xmm0, [rel max_diff]
    vmaxss xmm0, xmm0, xmm3
    movss [rel max_diff], xmm0
    mov edi, 1
    lea rsi, [msg_row]
    call write_cstr
    mov rsi, rbx
    mov edi, 1
    call write_u64
    mov edi, 1
    lea rsi, [msg_got]
    call write_cstr
    vmovss xmm0, [rel y_out+rbx*4]
    call print_f32
    mov edi, 1
    lea rsi, [msg_exp]
    call write_cstr
    vmovss xmm0, [r10+rbx*4]
    call print_f32
    mov edi, 1
    lea rsi, [msg_diff]
    call write_cstr
    vmovss xmm0, [rel y_out+rbx*4]
    vsubss xmm0, xmm0, [r10+rbx*4]
    vandps xmm0, xmm0, [rel abs_mask]
    call print_f32
    mov edi, 1
    lea rsi, [nl]
    call write_cstr
    inc rbx
    jmp .cmp_row
.done:
    mov edi, 1
    lea rsi, [msg_max]
    call write_cstr
    vmovss xmm0, [rel max_diff]
    call print_f32
    mov edi, 1
    lea rsi, [nl]
    call write_cstr
    vmovss xmm0, [rel max_diff]
    vmovss xmm1, [rel thresh]
    vcomiss xmm0, xmm1
    ja .bad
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

; print_f32: xmm0 = f32 -> signed "-d.dd" (2 decimals)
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
abs_mask: dd 0x7fffffff, 0, 0x7fffffff, 0
thresh:   dd 0x3a83126f                  ; 0.001f
