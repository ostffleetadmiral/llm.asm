; ============================================================================
; main.asm — 08-lfm2 entrypoint: load GGUF, run greedy decode, print tokens.
;
;   lfm2-asm MODEL.gguf [tok tok ...]
;     with token args : each arg is fed as a prompt token (pos 0..), the argmax
;                       result of each step is printed as a decimal id.
;     without args     : 8 steps starting from token 1 (smoke test).
; ============================================================================

bits 64
default rel

%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"
%endif
%include "isa.inc"

extern sys_exit_group
extern write_cstr
extern write_u64
extern parse_u64
extern str_len

extern lfm2_init, lfm2_step, lfm2_reset, logits, sys_write_all, str_eq, g_trace

global _start

section .rodata
nl:        db 10,0
msg_usage: db 'usage: lfm2-asm MODEL.gguf [tok ...]',10,0
msg_fail:  db 'lfm2-asm: init failed',10,0
msg_tok:   db 'tok=',0
s_dump:    db '--dump',0
s_trace:   db '--trace',0

section .bss
g_argc:     resq 1
g_argv:     resq 1
g_dump:     resb 1

section .text

_start:
    mov rdi, [rsp]
    lea rsi, [rsp+8]
    mov [g_argc], rdi
    mov [g_argv], rsi
    cmp rdi, 2
    jl .usage
    ; scan argv[2..] for --dump
    mov r12, rsi                        ; argv base
    mov rbx, [g_argc]                   ; argc (callee-saved)
    mov rcx, 2
.dscan:
    cmp rcx, rbx
    jae .dscan_done
    mov rdx, [r12+rcx*8]
    mov rdi, rdx
    lea rsi, [s_dump]
    call str_eq
    test rax, rax
    jz .dnext1
    mov byte [g_dump], 1
.dnext1:
    mov rdx, [r12+rcx*8]
    mov rdi, rdx
    lea rsi, [s_trace]
    call str_eq
    test rax, rax
    jz .dnext
    mov byte [g_trace], 1
.dnext:
    inc rcx
    jmp .dscan
.dscan_done:
    mov rdi, [g_argv]
    mov rdi, [rdi+8]                    ; argv[1] = model path
    call lfm2_init
    test rax, rax
    jnz .init_fail
    call lfm2_reset
    mov rax, [g_argc]
    cmp rax, 3
    jge .have_toks
    ; default smoke: token 1, 8 steps
    mov rbx, 8
    mov r12, 1                          ; current token
    mov r13, 0                          ; pos
.deflp:
    test rbx, rbx
    jz .done
    mov rdi, r12
    mov rsi, r13
    call lfm2_step
    mov r12, rax                        ; feed argmax back (before print clobbers rax)
    call print_tok
    call maybe_dump
    inc r13
    dec rbx
    jmp .deflp
.have_toks:
    ; argv[2..] are prompt tokens; run one step each, print each argmax,
    ; and continue feeding argmax for one extra step per token? No:
    ; feed the listed tokens in order; after the list, keep generating
    ; 8 more tokens from the last argmax.
    mov r14, 2                          ; argv index
    xor r13d, r13d                      ; pos
.toklp:
    mov rax, [g_argc]
    cmp r14, rax
    jae .gen
    mov rdi, [g_argv]
    mov rax, r14
    shl rax, 3
    mov rdi, [rdi+rax]                  ; argv[r14]
    cmp byte [rdi], '-'
    je .tokskip
    call parse_u64
    mov r12, rax                        ; prompt token
    mov rdi, r12
    mov rsi, r13
    call lfm2_step
    mov r12, rax                        ; next input = argmax (greedy)
    call print_tok
    call maybe_dump
    inc r13
    inc r14
    jmp .toklp
.tokskip:
    inc r14
    jmp .toklp
.gen:
    mov rbx, 8
.genlp:
    test rbx, rbx
    jz .done
    mov rdi, r12
    mov rsi, r13
    call lfm2_step
    mov r12, rax
    call print_tok
    call maybe_dump
    inc r13
    dec rbx
    jmp .genlp
.done:
    xor edi, edi
    call sys_exit_group
.usage:
    mov edi, 1
    lea rsi, [msg_usage]
    call write_cstr
    mov edi, 1
    call sys_exit_group
.init_fail:
    mov edi, 1
    lea rsi, [msg_fail]
    call write_cstr
    mov edi, 1
    call sys_exit_group

; write logits (65536 f32) to fd 2 if --dump
maybe_dump:
    cmp byte [g_dump], 0
    je .ret
    lea rsi, [rel logits]
    mov edx, 65536*4
    mov edi, 2
    call sys_write_all
.ret:
    ret

; print "tok=<rax>\n"
print_tok:
    push rax
    push rbx
    push rcx
    push rdx
    mov edi, 1
    lea rsi, [msg_tok]
    call write_cstr
    pop rdx
    pop rcx
    pop rbx
    pop rax
    mov rsi, rax
    mov rdi, 1
    call write_u64
    mov edi, 1
    lea rsi, [nl]
    call write_cstr
    ret
