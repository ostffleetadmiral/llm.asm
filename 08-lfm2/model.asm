; ============================================================================
; model.asm — LFM2-24B-A2B forward pass (oracle-exact, single token)
;
;   lfm2_init(path)          -> rax = 0 ok / -1
;   lfm2_step(token, pos)    -> rax = argmax token id ; logits in g_logits
;   lfm2_reset()             -> zero KV + conv state
;
; Mirrors tools/lfm2_oracle.py step() exactly.
; ============================================================================

bits 64
default rel

%ifndef AVX1
%define AVX1 0
%endif
%include "constants.inc"
%include "isa.inc"

%if AVX1
%include "f16_sse2.inc"
%endif

extern gguf_load, gguf_free, gguf_find, gguf_meta, gguf_tensor
extern sys_write_all, sys_exit_group
extern str_len, write_cstr, write_u64, write_f64_2dp
extern gguf_q4k_gemv, gguf_q6k_gemv
extern rmsnorm_f32, rope_heads_f32, softmax_f32
extern pool_init, pool_dispatch
extern job_il, job_chosen, partbuf, ws_area
extern silu_mul_f32, vec_add_f32, gemv_f32, conv3_f32
extern f32_sigmoid, f32_exp, f32_log, sincos_f64
extern quantize_q8, dequant_q6k_row
extern sys_write_all

global lfm2_init, lfm2_step, lfm2_reset, logits, g_trace, expert_run

N_LAYER   equ 40
N_EMBD    equ 2048
N_HEAD    equ 32
N_KV      equ 8
HEAD_DIM  equ 64
N_ROT     equ 32
CTX       equ 4096
N_EXPERT  equ 64
TOP_K     equ 4
EXP_FF    equ 1536
DENSE_FF  equ 11776
N_VOCAB   equ 65536
D_CONV    equ 2
N_ATTN    equ 10
N_CONV    equ 30
N_DENSE   equ 2
KV_BUF_SIZE   equ N_ATTN*2*N_KV*CTX*HEAD_DIM*4
CONV_BUF_SIZE equ N_CONV*D_CONV*N_EMBD*4
%define WS_GV   0
%define WS_UV   6144
%define WS_GUV  12288
%define WS_QG   18432
%define WS_SIZE 20736

S_Q     equ 0
S_K     equ 1
S_V     equ 2
S_OUT   equ 3
S_QN    equ 4
S_KN    equ 5
S_AN    equ 6
S_FN    equ 7
S_IN    equ 8
S_OUTP  equ 9
S_CW    equ 10
S_RTR   equ 11
S_BIAS  equ 12
S_FG    equ 13
S_FU    equ 14
S_FD    equ 15
S_EG    equ 16
S_EU    equ 17
S_ED    equ 18
LT_STRIDE equ 176

section .rodata
align 16
d_eps:      dd 0x3727c5ac              ; 1e-5f
d_invsqh:   dd 0x3e000000              ; 0.125
d_wfloor:   dd 0x38800000              ; 6.103515625e-5f
d_one:      dd 1.0
d_fltmin:   dd 0xFF7FFFFF              ; -FLT_MAX
align 16
inv_freq:
    dq 0x3ff0000000000000
    dq 0x3fe4c7bbfcc7c63c
    dq 0x3fdafd1354c40d51
    dq 0x3fd186a0714c181b
    dq 0x3fc6c310e3769f3e
    dq 0x3fbd8ffaadd33b08
    dq 0x3fb33281b6744ae1
    dq 0x3fa8eec7def5d56c
    dq 0x3fa030dc4ea03a72
    dq 0x3f9507315134befb
    dq 0x3f8b4f7e2b2c2a95
    dq 0x3f81bc25a3dde2ab
    dq 0x3f77089380241edf
    dq 0x3f6dea41aad97caa
    dq 0x3f636d219065ac0b
    dq 0x3f593aeb8454ade1
    dq 0x3f50624dd2f1a9fc
    dq 0x3f4547686f641ef5
    dq 0x3f3ba2e4b0e98678
    dq 0x3f31f24e46f5db3f
    dq 0x3f274eea61c12623
    dq 0x3f1e459c57e28a47
    dq 0x3f13a874711aec6c
    dq 0x3f0987f7ad03ecfa
    dq 0x3f009456549be1bd
    dq 0x3ef58863a71f7be2
    dq 0x3eebf749e693a057
    dq 0x3ee2291c4db002bc
    dq 0x3ed7961810874a9f
    dq 0x3ecea20dfed26b2d
    dq 0x3ec3e47c7b496466
    dq 0x3eb9d5ef1f0f0812

sfx_q:    db 'attn_q.weight',0
sfx_k:    db 'attn_k.weight',0
sfx_v:    db 'attn_v.weight',0
sfx_out:  db 'attn_output.weight',0
sfx_qn:   db 'attn_q_norm.weight',0
sfx_kn:   db 'attn_k_norm.weight',0
sfx_an:   db 'attn_norm.weight',0
sfx_fn:   db 'ffn_norm.weight',0
sfx_in:   db 'shortconv.in_proj.weight',0
sfx_outp: db 'shortconv.out_proj.weight',0
sfx_cw:   db 'shortconv.conv.weight',0
sfx_rtr:  db 'ffn_gate_inp.weight',0
sfx_bias: db 'exp_probs_b.bias',0
sfx_fg:   db 'ffn_gate.weight',0
sfx_fu:   db 'ffn_up.weight',0
sfx_fd:   db 'ffn_down.weight',0
sfx_eg:   db 'ffn_gate_exps.weight',0
sfx_eu:   db 'ffn_up_exps.weight',0
sfx_ed:   db 'ffn_down_exps.weight',0

sfx_tbl:
    dq sfx_q, sfx_k, sfx_v, sfx_out, sfx_qn, sfx_kn, sfx_an, sfx_fn
    dq sfx_in, sfx_outp, sfx_cw, sfx_rtr, sfx_bias
    dq sfx_fg, sfx_fu, sfx_fd, sfx_eg, sfx_eu, sfx_ed

k_embd:   db 'token_embd.weight',0
k_embd_len equ $-k_embd-1
k_embdn:  db 'token_embd_norm.weight',0
k_embdn_len equ $-k_embdn-1
k_blk:    db 'lfm2moe.block_count',0
k_blk_len equ $-k_blk-1
k_vocab:  db 'lfm2moe.vocab_size',0
k_vocab_len equ $-k_vocab-1
k_len:    db 'lfm2moe.embedding_length',0
k_len_len equ $-k_len-1
k_kvh:    db 'lfm2moe.attention.head_count_kv',0
k_kvh_len equ $-k_kvh-1

msg_init: db 'lfm2: init ok',10,0
msg_fail: db 'lfm2: load failed',10,0

section .bss
lt:         resb N_LAYER * LT_STRIDE
is_attn:    resb N_LAYER
attn_idx:   resb N_LAYER
conv_idx:   resb N_LAYER
g_embd:     resq 1
g_embdn:    resq 1
g_embd_row: resq 1
cur:        resd N_EMBD
xb:         resd N_EMBD
hb:         resd N_EMBD
qb:         resd N_HEAD*HEAD_DIM
kb:         resd N_KV*HEAD_DIM
vb:         resd N_KV*HEAD_DIM
bcx:        resd 3*N_EMBD
bxx:        resd N_EMBD
aout:       resd N_HEAD*HEAD_DIM
proj:       resd N_EMBD
yv:         resd N_EMBD
ffout:      resd N_EMBD
gv:         resd DENSE_FF
uv:         resd DENSE_FF
guv:        resd DENSE_FF
dv:         resd N_EMBD
scores:     resd CTX
lg:         resd N_EXPERT
pw:         resd N_EXPERT
sel:        resd N_EXPERT
chosen:     resq TOP_K
expw:       resd TOP_K
outf:       resd N_EMBD
logits:     resd N_VOCAB
actH:       resb 4096
actG:       resb 20480
rcos:       resd N_ROT
rsin:       resd N_ROT
namebuf:    resb 80
g_trace:    resb 1
kv_buf:     resb KV_BUF_SIZE
conv_buf:   resb CONV_BUF_SIZE

section .text

; ===========================================================================
; itoa32: eax=u32, rdi=buf -> rax=len ; digits written at buf
; ===========================================================================
itoa32:
    push rbx
    push rcx
    push rdx
    mov rbx, rdi
    lea rcx, [rbx+15]
    mov byte [rcx], 0
.d:
    xor edx, edx
    mov r8d, 10
    div r8d
    add dl, '0'
    dec rcx
    mov [rcx], dl
    test rax, rax
    jnz .d
    lea rdx, [rbx+15]
    sub rdx, rcx                        ; digit count
    xor r8d, r8d
.cp:
    cmp r8d, edx
    jae .cpd
    mov al, [rcx+r8]
    mov [rbx+r8], al
    inc r8d
    jmp .cp
.cpd:
    mov rax, rdx
    pop rdx
    pop rcx
    pop rbx
    ret

; ===========================================================================
; dot_f32(rdi=a, rsi=b, edx=n) -> xmm0 ; n%4==0, 4-wide
; ===========================================================================
dot_f32:
    push rbx
    push rbp
    push r12
    push r13
    mov rbx, rdi
    mov rbp, rsi
    mov r12, rdx
    shl r12, 2                          ; nbytes
    vxorps xmm0, xmm0, xmm0
    xor r13d, r13d                      ; byte offset
.lp:
    cmp r13, r12
    jae .hs
    vmovups xmm1, [rbx+r13]
    vmovups xmm2, [rbp+r13]
    vmulps  xmm1, xmm1, xmm2
    vaddps  xmm0, xmm0, xmm1
    add r13, 16
    jmp .lp
.hs:
    vmovhlps xmm1, xmm0, xmm0
    vaddps  xmm0, xmm0, xmm1
    vshufps  xmm1, xmm0, xmm0, 1
    vaddss  xmm0, xmm0, xmm1
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; vec_axpy_f32(rdi=dst, rsi=src, edx=n, xmm0=alpha): dst[i]+=alpha*src[i]
; ===========================================================================
vec_axpy_f32:
    push rbx
    push rbp
    push r12
    push r13
    mov rbx, rdi
    mov rbp, rsi
    mov r12, rdx
    shl r12, 2                          ; nbytes
    movaps xmm4, xmm0
    vshufps xmm4, xmm4, xmm4, 0        ; alpha broadcast to all 4 lanes
    xor r13d, r13d                      ; byte offset
.lp:
    cmp r13, r12
    jae .done
    vmovups xmm0, [rbx+r13]
    vmovups xmm1, [rbp+r13]
    vmulps  xmm1, xmm1, xmm4
    vaddps  xmm0, xmm0, xmm1
    vmovups [rbx+r13], xmm0
    add r13, 16
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; vec_mul_f32(rdi=a, rsi=b, rdx=out, ecx=n): out[i]=a[i]*b[i]
; ===========================================================================
vec_mul_f32:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    mov rbx, rdi
    mov rbp, rsi
    mov r12, rdx
    mov r13, rcx
    shl r13, 2                          ; nbytes
    xor r14d, r14d                      ; byte offset
.lp:
    cmp r14, r13
    jae .done
    vmovups xmm0, [rbx+r14]
    vmovups xmm1, [rbp+r14]
    vmulps  xmm0, xmm0, xmm1
    vmovups [r12+r14], xmm0
    add r14, 16
    jmp .lp
.done:
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; copy_f32(rdi=src, rsi=dst, edx=nbytes)  ; nbytes%16==0
; ===========================================================================
copy_f32:
    push rbx
    push rbp
    push r12
    push r13
    mov rbx, rdi
    mov rbp, rsi
    mov r12, rdx                        ; nbytes
    xor r13d, r13d                      ; byte offset
.lp:
    cmp r13, r12
    jae .done
    vmovups xmm0, [rbx+r13]
    vmovups [rbp+r13], xmm0
    add r13, 16
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; gemv_q(rdi=W, esi=ggml_type, edx=K, ecx=M, r8=act, r9=y)
; act layout (quantize_q8): xq[K] | xs[K/32 f32] | xsum32[K/32 i32] |
;                           xsum16[K/16 i32]
; type 12 = Q4_K (xsum32), type 14 = Q6_K (xsum16); else no-op
; ===========================================================================
gemv_q:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                        ; W
    movzx r14d, si                      ; type
    mov r13, rdx                        ; K
    mov r15, rcx                        ; M
    mov r12, r8                         ; act
    mov rax, r13
    shr rax, 5                          ; nb = K/32
    lea rbp, [r12+r13]                  ; xs = act + K
    lea r10, [rbp+rax*4]                ; s32 = xs + nb*4
    lea r11, [r10+rax*4]                ; s16 = s32 + nb*4
    sub rsp, 8
    mov [rsp], r9                        ; y -> stack arg for gemv
    cmp r14d, 12
    je .q4
    cmp r14d, 14
    je .q6
    add rsp, 8
    jmp .out
.q4:
    mov rdi, rbx
    mov rsi, r13
    mov rdx, r15
    mov rcx, r12
    mov r8, rbp
    mov r9, r10
    call gguf_q4k_gemv
    jmp .out
.q6:
    mov rdi, rbx
    mov rsi, r13
    mov rdx, r15
    mov rcx, r12
    mov r8, rbp
    mov r9, r11
    call gguf_q6k_gemv
.out:
    add rsp, 8
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; lt_get(edi=il, esi=slot) -> rax = tensor host ptr (0 if missing), dl=type
; lt layout per layer (LT_STRIDE=176): ptrs at +slot*8, types at +152+slot
; ===========================================================================
lt_get:
    mov eax, edi
    imul rax, rax, LT_STRIDE
    lea rcx, [lt+rax]
    movzx edx, byte [rcx+152+rsi]
    mov eax, esi
    shl eax, 3
    mov rax, [rcx+rax]
    ret

; ===========================================================================
; meta_u32(rdi=key, rsi=keylen) -> eax = u32 value (0 if missing)
; reads low 32 bits of val_ptr (works for u32/i32/u64/i64 small values)
; ===========================================================================
meta_u32:
    push rbx
    push r12
    mov rbx, rdi
    mov r12, rsi
    call gguf_meta
    test rax, rax
    jz .miss
    mov rax, [rax+16]                   ; val_ptr
    mov eax, [rax]
    pop r12
    pop rbx
    ret
.miss:
    xor eax, eax
    pop r12
    pop rbx
    ret

; ===========================================================================
; cstr_len(rdi) -> rax = strlen
; ===========================================================================
cstr_len:
    xor eax, eax
.lp:
    cmp byte [rdi+rax], 0
    je .done
    inc rax
    jmp .lp
.done:
    ret

; ===========================================================================
; resolve_slot(edi=il, esi=slot): build "blk.N.sfx", gguf_find, store ptr+type
; ===========================================================================
resolve_slot:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d, edi                       ; il
    mov ebp, esi                        ; slot (r13 unsafe: gguf_find clobbers)
    lea r14, [namebuf]                  ; r14 = name base
    mov byte [r14], 'b'
    mov byte [r14+1], 'l'
    mov byte [r14+2], 'k'
    mov byte [r14+3], '.'
    lea rdi, [r14+4]
    mov eax, r12d
    call itoa32                         ; digits at r14+4, len=rax
    lea r15, [r14+4+rax]                ; r15 = after digits
    mov byte [r15], '.'
    inc r15                             ; r15 = suffix dest
    mov eax, ebp
    shl eax, 3
    lea rcx, [sfx_tbl+rax]
    mov rsi, [rcx]                      ; suffix ptr
    mov rdi, rsi
    call cstr_len                       ; rax = suffix len (rsi preserved)
    mov rbx, rax                        ; suffix len
    mov rdx, r15
    sub rdx, r14
    add rdx, rbx                        ; total name len
    mov rdi, r15                        ; dest
    ; rsi still = suffix ptr
    mov rcx, rax
    rep movsb                           ; copy suffix -> namebuf
    ; find
    mov rdi, r14
    mov rsi, rdx
    call gguf_find                      ; rax = rec or 0
    ; store
    mov rcx, r12
    imul rcx, rcx, LT_STRIDE
    lea rcx, [lt+rcx]
    test rax, rax
    jz .miss
    mov edx, [rax+16]                   ; ggml type
    mov rdi, rax
    call gguf_tensor                    ; rax = host ptr
    mov [rcx+rbp*8], rax
    mov [rcx+152+rbp], dl
    jmp .out
.miss:
    mov qword [rcx+rbp*8], 0
    mov byte [rcx+152+rbp], 0
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; resolve_all: il 0..39 x slot 0..18
; ===========================================================================
resolve_all:
    push rbx
    push rbp
    push r12
    push r13
    xor r12d, r12d                      ; il
.il:
    cmp r12d, N_LAYER
    jae .done
    xor r13d, r13d                      ; slot
.sl:
    cmp r13d, 19
    jae .iln
    mov edi, r12d
    mov esi, r13d
    call resolve_slot
    inc r13d
    jmp .sl
.iln:
    inc r12d
    jmp .il
.done:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; lfm2_init(rdi=path) -> rax = 0 ok / -1
; ===========================================================================
lfm2_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                        ; path
    mov rdi, rbx
    call gguf_load
    test rax, rax
    jns .loaded
    jmp .fail
.loaded:
    ; sanity: block_count==40, vocab==65536, embd==2048
    lea rdi, [k_blk]
    mov esi, k_blk_len
    call meta_u32
    cmp eax, N_LAYER
    jne .fail
    lea rdi, [k_vocab]
    mov esi, k_vocab_len
    call meta_u32
    cmp eax, N_VOCAB
    jne .fail
    lea rdi, [k_len]
    mov esi, k_len_len
    call meta_u32
    cmp eax, N_EMBD
    jne .fail
    ; ---- layer kinds from head_count_kv array ----
    lea rdi, [k_kvh]
    mov esi, k_kvh_len
    call gguf_meta
    test rax, rax
    jz .fail
    mov r14, [rax+16]                   ; val_ptr -> elems
    mov r15, [rax+32]                   ; count
    mov ecx, [rax+28]                   ; elem_type
    ; elem size: 8 for u64/i64 (10,11), else 4
    cmp ecx, 10
    je .esz8
    cmp ecx, 11
    je .esz8
    mov ebp, 4
    jmp .ek
.esz8:
    mov ebp, 8
.ek:
    xor r12d, r12d                      ; ai (attn count)
    xor r13d, r13d                      ; ci (conv count)
    xor ebx, ebx                        ; i
.kloop:
    cmp rbx, r15
    jae .kdone
    ; val = elem[i]
    mov rax, rbx
    imul rax, rbp
    mov eax, [r14+rax]                  ; low dword (nonzero check ok for u32/i32)
    test eax, eax
    jz .conv
    mov [is_attn+rbx], byte 1
    mov [attn_idx+rbx], r12b
    inc r12d
    jmp .kid
.conv:
    mov [is_attn+rbx], byte 0
    mov [attn_idx+rbx], byte 0xFF
    mov [conv_idx+rbx], r13b
    inc r13d
.kid:
    inc rbx
    jmp .kloop
.kdone:
    cmp r12d, N_ATTN
    jne .fail
    cmp r13d, N_CONV
    jne .fail
    ; ---- thread pool for MoE expert parallelism ----
    xor edi, edi
    call pool_init
    ; ---- resolve all layer tensors ----
    call resolve_all
    ; ---- token_embd + norm ----
    lea rdi, [k_embd]
    mov esi, k_embd_len
    call gguf_find
    test rax, rax
    jz .fail
    mov rdi, rax
    call gguf_tensor
    mov [g_embd], rax
    mov qword [g_embd_row], 1680        ; 2048*210/256
    lea rdi, [k_embdn]
    mov esi, k_embdn_len
    call gguf_find
    test rax, rax
    jz .fail
    mov rdi, rax
    call gguf_tensor
    mov [g_embdn], rax
    mov edi, 1
    lea rsi, [msg_init]
    call write_cstr
    xor eax, eax
    jmp .out
.fail:
    mov edi, 1
    lea rsi, [msg_fail]
    call write_cstr
    mov rax, -1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; lfm2_reset: zero kv_buf + conv_buf
; ===========================================================================
lfm2_reset:
    push rbx
    push rcx
    push rdi
    lea rdi, [kv_buf]
    mov ecx, KV_BUF_SIZE
    xor eax, eax
    rep stosb
    lea rdi, [conv_buf]
    mov ecx, CONV_BUF_SIZE
    rep stosb
    pop rdi
    pop rcx
    pop rbx
    ret

; ===========================================================================
; rope_setup(rsi=pos): fill rcos/rsin[32] f32 from inv_freq f64 table
; ===========================================================================
rope_setup:
    push rbx
    push rbp
    push r12
    push r13
    mov r12, rsi                        ; pos
    cvtsi2sd xmm7, r12                  ; pos f64
    xor ebx, ebx                        ; i
.lp:
    cmp ebx, N_ROT
    jae .done
    mov eax, ebx
    mov rcx, rax
    shl rcx, 3
    vmovsd xmm0, [inv_freq+rcx]
    vmulsd xmm0, xmm0, xmm7             ; ang = pos*inv_freq
    call sincos_f64                     ; xmm0=cos f32, xmm1=sin f32
    mov eax, ebx
    movss [rcos+rax*4], xmm0
    movss [rsin+rax*4], xmm1
    inc ebx
    jmp .lp
.done:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; lt_w(il, slot) -> rax = tensor ptr ; inlined pattern:
;   mov eax,r14d; imul rax,rax,LT_STRIDE; lea rcx,[lt+rax+slot*8]; mov rax,[rcx]
; lt_t(il, slot) -> al = type byte at lt+il*176+152+slot
; ===========================================================================

; ===========================================================================
; gnorm_heads_f32(rdi=x, esi=nheads, edx=hd, rcx=w, xmm0=eps)
; Oracle semantics: GLOBAL rmsnorm over nheads*hd elems (single scale),
; weight w[d] applied per column (period hd). In-place.
; ===========================================================================
gnorm_heads_f32:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                        ; x
    mov r13, rsi                        ; nheads
    mov r14, rdx                        ; hd
    mov r12, rcx                        ; w
    mov rbp, r13
    imul rbp, r14                       ; total elems = nheads*hd
    ; ---- pass1: sumsq over all elems (4-wide) ----
    vxorps xmm1, xmm1, xmm1
    xor r15d, r15d                      ; elem idx
.sq:
    cmp r15, rbp
    jae .sqh
    movups xmm2, [rbx+r15*4]
    vmulps xmm2, xmm2, xmm2
    vaddps xmm1, xmm1, xmm2
    add r15, 4
    jmp .sq
.sqh:
    movaps xmm2, xmm1
    shufps xmm2, xmm1, 0x4E
    vaddps xmm2, xmm2, xmm1
    movaps xmm1, xmm2
    shufps xmm1, xmm1, 0xB1
    vaddss xmm1, xmm1, xmm2             ; total sumsq (lane0)
    cvtsi2ss xmm2, rbp                  ; total as f32
    vdivss xmm1, xmm1, xmm2             ; mean
    vaddss xmm1, xmm1, xmm0             ; + eps
    vsqrtss xmm1, xmm1, xmm1
    movss xmm2, [d_one]
    vdivss xmm1, xmm2, xmm1             ; inv
    shufps xmm1, xmm1, 0                 ; broadcast
    ; ---- pass2: per head, out[h*hd+d] = x*inv*w[d] ----
    xor r15d, r15d                      ; h
.h:
    cmp r15, r13
    jae .done
    mov rdx, r15
    imul rdx, r14
    shl rdx, 2
    lea rdx, [rbx+rdx]                  ; xhead ptr
    xor ecx, ecx                        ; d
.d:
    cmp rcx, r14
    jae .hn
    movups xmm2, [rdx+rcx*4]
    vmulps xmm2, xmm2, xmm1             ; * inv
    movups xmm3, [r12+rcx*4]            ; w[d..]
    vmulps xmm3, xmm3, xmm2
    movups [rdx+rcx*4], xmm3
    add rcx, 4
    jmp .d
.hn:
    inc r15d
    jmp .h
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; do_attn: r14=il, r13=pos -> writes proj[2048]
; ===========================================================================
do_attn:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax, r14d
    imul rax, rax, LT_STRIDE
    lea rbp, [lt+rax]                   ; layer record
    ; q -> qb (M=2048)
    mov rdi, [rbp+S_Q*8]
    movzx esi, byte [rbp+152+S_Q]
    mov edx, N_EMBD
    mov ecx, N_EMBD
    lea r8, [actH]
    lea r9, [qb]
    call gemv_q
    ; k -> kb (M=512)
    mov rdi, [rbp+S_K*8]
    movzx esi, byte [rbp+152+S_K]
    mov edx, N_EMBD
    mov ecx, N_KV*HEAD_DIM
    lea r8, [actH]
    lea r9, [kb]
    call gemv_q
    ; v -> vb (M=512)
    mov rdi, [rbp+S_V*8]
    movzx esi, byte [rbp+152+S_V]
    mov edx, N_EMBD
    mov ecx, N_KV*HEAD_DIM
    lea r8, [actH]
    lea r9, [vb]
    call gemv_q
    ; TRACE2: il==2 && pos==1 -> dump raw q/k/v pre-norm
    cmp r14d, 2
    jne .nodbg3
    cmp r13d, 1
    jne .nodbg3
    cmp byte [g_trace], 0
    je .nodbg3
    lea rsi, [qb]
    mov edx, N_HEAD*HEAD_DIM*4
    mov edi, 2
    call sys_write_all
    lea rsi, [kb]
    mov edx, N_KV*HEAD_DIM*4
    mov edi, 2
    call sys_write_all
    lea rsi, [vb]
    mov edx, N_KV*HEAD_DIM*4
    mov edi, 2
    call sys_write_all
.nodbg3:
    ; per-head q/k rmsnorm (in-place); eps in xmm0
    movss xmm0, [d_eps]
    lea rdi, [qb]
    mov esi, N_HEAD
    mov edx, HEAD_DIM
    mov rcx, [rbp+S_QN*8]
    call gnorm_heads_f32
    movss xmm0, [d_eps]
    lea rdi, [kb]
    mov esi, N_KV
    mov edx, HEAD_DIM
    mov rcx, [rbp+S_KN*8]
    call gnorm_heads_f32
    ; rope
    mov rsi, r13
    call rope_setup
    lea rdi, [qb]
    mov esi, N_HEAD
    mov edx, HEAD_DIM
    mov ecx, N_ROT
    lea r8, [rcos]
    lea r9, [rsin]
    call rope_heads_f32
    lea rdi, [kb]
    mov esi, N_KV
    mov edx, HEAD_DIM
    mov ecx, N_ROT
    lea r8, [rcos]
    lea r9, [rsin]
    call rope_heads_f32
    ; TRACE: il==2 && pos==1 -> dump qb,kb,vb,aout-marker
    cmp r14d, 2
    jne .nodbg
    cmp r13d, 1
    jne .nodbg
    cmp byte [g_trace], 0
    je .nodbg
    lea rsi, [qb]
    mov edx, N_HEAD*HEAD_DIM*4
    mov edi, 2
    call sys_write_all
    lea rsi, [kb]
    mov edx, N_KV*HEAD_DIM*4
    mov edi, 2
    call sys_write_all
    lea rsi, [vb]
    mov edx, N_KV*HEAD_DIM*4
    mov edi, 2
    call sys_write_all
.nodbg:
    ; ---- KV store: ai = attn_idx[il] ----
    movzx r12d, byte [attn_idx+r14]
    ; kv region elems per attn layer = 2*N_KV*CTX*HEAD_DIM
    mov rax, r12
    imul rax, rax, 2*N_KV*CTX*HEAD_DIM
    shl rax, 2                          ; byte offset of this attn layer
    lea r15, [kv_buf+rax]               ; K region base
    ; K head stride elems = CTX*HEAD_DIM ; slot offset = pos*HEAD_DIM
    ; for kh 0..7: dst = K + (kh*CTX+pos)*64*4 ; src = kb + kh*64*4 ; nbytes=256
    xor ebx, ebx                        ; kh
.kv:
    cmp ebx, N_KV
    jae .kvd
    ; dst addr
    mov rax, rbx
    imul rax, rax, CTX
    add rax, r13                        ; + pos
    imul rax, rax, HEAD_DIM
    shl rax, 2
    ; copy_f32(rdi=src, rsi=dst, edx=nbytes)
    mov rdi, rbx
    imul rdi, rdi, HEAD_DIM
    shl rdi, 2
    lea rdi, [kb+rdi]                   ; src = kb head
    lea rsi, [r15+rax]                  ; dst = K slot
    mov edx, HEAD_DIM*4
    call copy_f32
    inc ebx
    jmp .kv
.kvd:
    ; V region base -> r12 (attn_idx no longer needed)
    lea r12, [r15+N_KV*CTX*HEAD_DIM*4]
    ; ---- V store: dst = V + (kh*CTX+pos)*64*4, src = vb + kh*64*4 ----
    xor ebx, ebx
.vs:
    cmp ebx, N_KV
    jae .vsd
    mov rax, rbx
    imul rax, rax, CTX
    add rax, r13
    imul rax, rax, HEAD_DIM
    shl rax, 2
    lea rsi, [r12+rax]                  ; dst
    mov rdi, rbx
    imul rdi, rdi, HEAD_DIM
    shl rdi, 2
    lea rdi, [vb+rdi]                   ; src
    mov edx, HEAD_DIM*4
    call copy_f32
    inc ebx
    jmp .vs
.vsd:
    ; ---- scores + weighted V per q head ----
    mov r11d, r13d
    inc r11d                           ; npos = pos+1
    xor ebx, ebx                        ; h = 0..31
.att:
    cmp ebx, N_HEAD
    jae .attd
    mov eax, ebx
    shr eax, 2
    mov r8d, eax                        ; kh = h>>2
    mov r9d, ebx                        ; h
    xor r10d, r10d                      ; t
.sco:
    cmp r10d, r11d
    jae .scod
    ; Krow = Kregion + (kh*CTX + t)*64 elems
    mov rax, r8
    imul rax, rax, CTX
    add rax, r10
    imul rax, rax, HEAD_DIM
    shl rax, 2
    lea rsi, [r15+rax]
    ; q ptr = qb + h*64*4
    mov rdi, r9
    imul rdi, rdi, HEAD_DIM
    shl rdi, 2
    lea rdi, [qb+rdi]
    mov edx, HEAD_DIM
    call dot_f32
    vmulss xmm0, xmm0, [d_invsqh]
    mov eax, r10d
    movss [scores+rax*4], xmm0
    inc r10d
    jmp .sco
.scod:
    lea rdi, [scores]
    mov rsi, r11
    call softmax_f32
    ; zero aout head (16 xmm stores)
    mov rdi, r9
    imul rdi, rdi, HEAD_DIM
    shl rdi, 2
    lea rdi, [aout+rdi]
    vxorps xmm0, xmm0, xmm0
    xor eax, eax
.zl:
    cmp eax, HEAD_DIM*4
    jae .zld
    vmovups [rdi+rax], xmm0
    add rax, 16
    jmp .zl
.zld:
    xor r10d, r10d                      ; t
.wv:
    cmp r10d, r11d
    jae .wvd
    mov eax, r10d
    movss xmm0, [scores+rax*4]          ; alpha
    ; src = Vrow = Vbase + (kh*CTX+t)*64*4
    mov rax, r8
    imul rax, rax, CTX
    add rax, r10
    imul rax, rax, HEAD_DIM
    shl rax, 2
    lea rsi, [r12+rax]
    ; dst = aout + h*64*4
    mov rdi, r9
    imul rdi, rdi, HEAD_DIM
    shl rdi, 2
    lea rdi, [aout+rdi]
    mov edx, HEAD_DIM
    call vec_axpy_f32
    inc r10d
    jmp .wv
.wvd:
    inc ebx
    jmp .att
.attd:
    cmp r14d, 2
    jne .nodbg2
    cmp r13d, 1
    jne .nodbg2
    cmp byte [g_trace], 0
    je .nodbg2
    lea rsi, [aout]
    mov edx, N_HEAD*HEAD_DIM*4
    mov edi, 2
    call sys_write_all
    lea rsi, [scores]
    mov edx, N_EMBD*0+8                  ; npos*4 = 8 bytes for pos1
    mov edi, 2
    call sys_write_all
.nodbg2:
    ; attn_output proj: quantize aout(2048) -> actH ; gemv(S_OUT) -> proj
    lea rdi, [aout]
    mov esi, N_HEAD*HEAD_DIM
    lea rdx, [actH]
    call quantize_q8
    mov rdi, [rbp+S_OUT*8]
    movzx esi, byte [rbp+152+S_OUT]
    mov edx, N_EMBD
    mov ecx, N_EMBD
    lea r8, [actH]
    lea r9, [proj]
    call gemv_q
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; do_conv: r14=il -> proj[2048]
; ===========================================================================
do_conv:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax, r14d
    imul rax, rax, LT_STRIDE
    lea rbp, [lt+rax]
    ; in_proj: K=2048 M=6144 -> bcx
    mov rdi, [rbp+S_IN*8]
    movzx esi, byte [rbp+152+S_IN]
    mov edx, N_EMBD
    mov ecx, 3*N_EMBD
    lea r8, [actH]
    lea r9, [bcx]
    call gemv_q
    ; bxx = b * xv ; b=bcx[0..2047], xv=bcx[4096..6143] -> byte off 16384
    lea rdi, [bcx]
    lea rsi, [bcx+16384]
    lea rdx, [bxx]
    mov ecx, N_EMBD
    call vec_mul_f32
    ; conv state
    movzx eax, byte [conv_idx+r14]
    imul rax, rax, 2*N_EMBD*4
    lea rsi, [conv_buf+rax]              ; st
    mov rdx, [rbp+S_CW*8]                ; conv weight f32[6144]
    lea rcx, [yv]                        ; conv_out
    lea rdi, [bxx]
    mov r8d, N_EMBD
    call conv3_f32
    ; y = c_gate * conv_out ; c_gate = bcx[2048..4095] -> byte off 8192
    lea rdi, [bcx+8192]
    lea rsi, [yv]
    lea rdx, [yv]                        ; out aliases b (safe: same-index rw)
    mov ecx, N_EMBD
    call vec_mul_f32
    ; quantize yv -> actH ; out_proj -> proj
    lea rdi, [yv]
    mov esi, N_EMBD
    lea rdx, [actH]
    call quantize_q8
    mov rdi, [rbp+S_OUTP*8]
    movzx esi, byte [rbp+152+S_OUTP]
    mov edx, N_EMBD
    mov ecx, N_EMBD
    lea r8, [actH]
    lea r9, [proj]
    call gemv_q
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; do_dense: r14=il -> ffout[2048]
; ===========================================================================
do_dense:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov eax, r14d
    imul rax, rax, LT_STRIDE
    lea rbp, [lt+rax]
    ; gate -> gv
    mov rdi, [rbp+S_FG*8]
    movzx esi, byte [rbp+152+S_FG]
    mov edx, N_EMBD
    mov ecx, DENSE_FF
    lea r8, [actH]
    lea r9, [gv]
    call gemv_q
    ; up -> uv
    mov rdi, [rbp+S_FU*8]
    movzx esi, byte [rbp+152+S_FU]
    mov edx, N_EMBD
    mov ecx, DENSE_FF
    lea r8, [actH]
    lea r9, [uv]
    call gemv_q
    ; guv = silu(g)*u
    lea rdi, [gv]
    lea rsi, [uv]
    lea rdx, [guv]
    mov ecx, DENSE_FF
    call silu_mul_f32
    ; quantize guv -> actG
    lea rdi, [guv]
    mov esi, DENSE_FF
    lea rdx, [actG]
    call quantize_q8
    ; down -> ffout (K=11776 M=2048)
    mov rdi, [rbp+S_FD*8]
    movzx esi, byte [rbp+152+S_FD]
    mov edx, DENSE_FF
    mov ecx, N_EMBD
    lea r8, [actG]
    lea r9, [ffout]
    call gemv_q
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; qrow_bytes(edi=ggml_type, esi=K) -> rax = bytes per row (K%256==0 for quants)
; ===========================================================================
qrow_bytes:
    cmp edi, 12
    je .q4
    cmp edi, 14
    je .q6
    mov eax, esi
    shl eax, 2                          ; f32
    ret
.q4:
    mov eax, esi
    shr eax, 8
    imul eax, eax, 144
    ret
.q6:
    mov eax, esi
    shr eax, 8
    imul eax, eax, 210
    ret

; ===========================================================================
; expert_run(rdi=tid, esi=task, edx=par): evaluate expert job_chosen[task]
; at layer job_il; writes UNWEIGHTED down-proj output to
; partbuf[par*4+task][2048]. Per-tid scratch in ws_area.
; ===========================================================================
expert_run:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12d, edi                        ; tid
    mov r13d, esi                        ; task r
    mov r15d, edx                        ; par (partbuf ring index)
    mov eax, r12d
    imul rax, WS_SIZE
    lea r14, [ws_area+rax]               ; scratch base
    mov eax, [job_chosen+r13*4]
    mov rbx, rax                         ; e
    mov eax, [job_il]
    imul rax, rax, LT_STRIDE
    lea rbp, [lt+rax]                    ; layer record
    ; ---- gate_exps: off = e * EXP_FF * rowbytes(type,2048) ----
    movzx edi, byte [rbp+152+S_EG]
    mov esi, N_EMBD
    call qrow_bytes
    mov rcx, rax
    imul rcx, EXP_FF
    mov rax, rbx
    imul rax, rcx
    mov rdi, [rbp+S_EG*8]
    add rdi, rax
    movzx esi, byte [rbp+152+S_EG]
    mov edx, N_EMBD
    mov ecx, EXP_FF
    lea r8, [actH]
    lea r9, [r14+WS_GV]
    call gemv_q
    ; ---- up_exps -> uv ----
    movzx edi, byte [rbp+152+S_EU]
    mov esi, N_EMBD
    call qrow_bytes
    mov rcx, rax
    imul rcx, EXP_FF
    mov rax, rbx
    imul rax, rcx
    mov rdi, [rbp+S_EU*8]
    add rdi, rax
    movzx esi, byte [rbp+152+S_EU]
    mov edx, N_EMBD
    mov ecx, EXP_FF
    lea r8, [actH]
    lea r9, [r14+WS_UV]
    call gemv_q
    ; guv = silu(gv)*uv
    lea rdi, [r14+WS_GV]
    lea rsi, [r14+WS_UV]
    lea rdx, [r14+WS_GUV]
    mov ecx, EXP_FF
    call silu_mul_f32
    ; qg = quantize_q8(guv)
    lea rdi, [r14+WS_GUV]
    mov esi, EXP_FF
    lea rdx, [r14+WS_QG]
    call quantize_q8
    ; ---- down_exps: off = e * N_EMBD * rowbytes(type,1536) -> partbuf[r] ----
    movzx edi, byte [rbp+152+S_ED]
    mov esi, EXP_FF
    call qrow_bytes
    mov rcx, rax
    imul rcx, N_EMBD
    mov rax, rbx
    imul rax, rcx
    mov rdi, [rbp+S_ED*8]
    add rdi, rax
    movzx esi, byte [rbp+152+S_ED]
    mov edx, EXP_FF
    mov ecx, N_EMBD
    lea r8, [r14+WS_QG]
    mov eax, r15d
    shl eax, 2                          ; par*4
    add eax, r13d                       ; + task
    shl eax, 13                         ; * 8192 bytes
    lea r9, [partbuf+rax]
    call gemv_q
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; do_moe: r14=il -> ffout[2048] (accumulates weighted expert outputs)
; router logits use hb (rmsnormed ffn input, f32)
; ===========================================================================
do_moe:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov [job_il], r14d                   ; r14 clobbered below; keep il for workers
    mov eax, r14d
    imul rax, rax, LT_STRIDE
    lea rbp, [lt+rax]
    ; logits = W_rtr [64 x 2048] * hb
    mov rdi, [rbp+S_RTR*8]
    mov esi, N_EMBD
    mov edx, N_EXPERT
    lea rcx, [hb]
    lea r8, [lg]
    call gemv_f32
    ; sel[i] = sigmoid(lg[i]) + bias[i] ; pw[i] = sigmoid(lg[i])
    mov r15, [rbp+S_BIAS*8]             ; bias ptr
    xor ebx, ebx                        ; i
.sel:
    cmp ebx, N_EXPERT
    jae .seld
    mov eax, ebx
    cdqe
    movss xmm0, [lg+rax*4]
    call f32_sigmoid
    movss [pw+rax*4], xmm0
    addss xmm0, [r15+rax*4]
    movss [sel+rax*4], xmm0
    inc ebx
    jmp .sel
.seld:
    ; top-4 stable argmax on sel (chosen get -FLT_MAX)
    xor r12d, r12d                      ; r = 0..3
.top:
    cmp r12d, TOP_K
    jae .topd
    xor r13d, r13d                      ; j
    movss xmm1, [sel]
    xor r14d, r14d                      ; best j
.scan:
    cmp r13d, N_EXPERT
    jae .scand
    mov eax, r13d
    cdqe
    movss xmm2, [sel+rax*4]
    vucomiss xmm2, xmm1
    jbe .no
    movaps xmm1, xmm2
    mov r14d, r13d
.no:
    inc r13d
    jmp .scan
.scand:
    mov eax, r12d
    mov [chosen+rax*4], r14d
    movss xmm2, [d_fltmin]
    movss [sel+r14*4], xmm2
    inc r12d
    jmp .top
.topd:
    ; denom = max(sum pw[chosen], wfloor) ; expw[r] = pw[chosen[r]]/denom
    vxorps xmm0, xmm0, xmm0
    xor r13d, r13d
.sum:
    cmp r13d, TOP_K
    jae .sumd
    mov eax, [chosen+r13*4]
    cdqe
    addss xmm0, [pw+rax*4]
    inc r13d
    jmp .sum
.sumd:
    vmaxss xmm0, xmm0, [d_wfloor]
    xor r13d, r13d
.wd:
    cmp r13d, TOP_K
    jae .wdd
    mov eax, [chosen+r13*4]
    cdqe
    movss xmm1, [pw+rax*4]
    vdivss xmm1, xmm1, xmm0
    movss [expw+r13*4], xmm1
    inc r13d
    jmp .wd
.wdd:
    ; zero ffout (8192 bytes)
    lea rdi, [ffout]
    mov ecx, N_EMBD*4
    xor eax, eax
    rep stosb
    ; publish chosen -> job_chosen, dispatch to pool
    mov eax, [chosen]
    mov [job_chosen], eax
    mov eax, [chosen+4]
    mov [job_chosen+4], eax
    mov eax, [chosen+8]
    mov [job_chosen+8], eax
    mov eax, [chosen+12]
    mov [job_chosen+12], eax
    call pool_dispatch                  ; rax = job_par
    mov r14d, eax
    shl r14d, 15                        ; par * 32768
    lea r14, [partbuf+r14]              ; this job's partbuf ring
    ; ffout += expw[r] * partbuf[r]
    xor ebx, ebx                        ; r = 0..3
.comb:
    cmp ebx, TOP_K
    jae .expd
    mov eax, ebx
    movss xmm0, [expw+rax*4]
    mov eax, ebx
    shl eax, 13
    lea rsi, [r14+rax]
    lea rdi, [ffout]
    mov edx, N_EMBD
    call vec_axpy_f32
    inc ebx
    jmp .comb
.expd:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ===========================================================================
; lfm2_step(rdi=token, rsi=pos) -> rax = next token id (-1 if pos >= CTX)
; ===========================================================================
lfm2_step:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r12, rdi                        ; token
    mov r13, rsi                        ; pos
    cmp r13, CTX
    jae .bad
    ; cur = dequant token_embd row
    mov rax, [g_embd]
    mov rcx, [g_embd_row]
    imul r12, rcx
    add rax, r12
    mov rdi, rax
    mov esi, N_EMBD
    lea rdx, [cur]
    call dequant_q6k_row
    xor r14d, r14d                      ; il
.layer:
    cmp r14d, N_LAYER
    jae .final
    ; xb = rmsnorm(cur, attn_norm)
    mov eax, r14d
    imul rax, rax, LT_STRIDE
    lea rdx, [lt+rax+S_AN*8]
    mov rsi, [rdx]
    lea rdi, [cur]
    mov edx, N_EMBD
    lea rcx, [xb]
    movss xmm0, [d_eps]
    call rmsnorm_f32
    ; actH = quantize(xb)
    lea rdi, [xb]
    mov esi, N_EMBD
    lea rdx, [actH]
    call quantize_q8
    ; attn or conv -> proj
    movzx eax, byte [is_attn+r14]
    test al, al
    jz .conv
    call do_attn
    jmp .res1
.conv:
    call do_conv
.res1:
    ; cur += proj
    lea rdi, [cur]
    lea rsi, [proj]
    mov edx, N_EMBD
    call vec_add_f32
    ; hb = rmsnorm(cur, ffn_norm)
    mov eax, r14d
    imul rax, rax, LT_STRIDE
    lea rdx, [lt+rax+S_FN*8]
    mov rsi, [rdx]
    lea rdi, [cur]
    mov edx, N_EMBD
    lea rcx, [hb]
    movss xmm0, [d_eps]
    call rmsnorm_f32
    ; actH = quantize(hb)
    lea rdi, [hb]
    mov esi, N_EMBD
    lea rdx, [actH]
    call quantize_q8
    ; dense or moe -> ffout
    cmp r14d, N_DENSE
    jl .den
    call do_moe
    jmp .res2
.den:
    call do_dense
.res2:
    ; cur += ffout
    lea rdi, [cur]
    lea rsi, [ffout]
    mov edx, N_EMBD
    call vec_add_f32
    ; trace: if g_trace, write cur (8192B) to fd 2
    cmp byte [g_trace], 0
    je .notr
    lea rsi, [cur]
    mov edx, N_EMBD*4
    mov edi, 2
    call sys_write_all
.notr:
    inc r14d
    jmp .layer
.final:
    ; outf = rmsnorm(cur, token_embd_norm)
    mov rsi, [g_embdn]
    lea rdi, [cur]
    mov edx, N_EMBD
    lea rcx, [outf]
    movss xmm0, [d_eps]
    call rmsnorm_f32
    ; actH = quantize(outf)
    lea rdi, [outf]
    mov esi, N_EMBD
    lea rdx, [actH]
    call quantize_q8
    ; logits = token_embd.weight(Q6_K) @ actH  (tied lm_head)
    mov rdi, [g_embd]
    mov esi, 14                          ; Q6_K
    mov edx, N_EMBD
    mov ecx, N_VOCAB
    lea r8, [actH]
    lea r9, [logits]
    call gemv_q
    ; argmax over 65536 logits (first max wins, stable)
    xor ebx, ebx
    movss xmm0, [logits]
    mov ecx, 1
.am:
    cmp ecx, N_VOCAB
    jae .amd
    movss xmm1, [logits+rcx*4]
    vucomiss xmm1, xmm0
    jbe .amn
    movaps xmm0, xmm1
    mov ebx, ecx
.amn:
    inc ecx
    jmp .am
.amd:
    mov rax, rbx
    jmp .out
.bad:
    mov rax, -1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
