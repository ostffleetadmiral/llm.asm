; ============================================================================
; q4k.asm — GGUF-native Q4_K row dot product x Q8_0 activations
;
; Weight layout (GGUF block_q4_K, 144 bytes per 256 weights):
;   [0:2]  fp16 d        [2:4]  fp16 dmin
;   [4:16] 12 bytes: 8x 6-bit scales + 8x 6-bit mins (get_scale_min_k4)
;   [16:144] 128 bytes qs: 4 groups of 32B; group g covers weights
;            64g..64g+63: low nibbles -> sub-block 2g, high -> 2g+1
;
; Activations (Q8_0, per 32 weights): xq int8 codes, xs fp32 scale,
; xsum int32 sum of codes. x = xq * xs.
;
; Math per 256-superblock, sub-block j (32 weights):
;   w_i = d*sc_j*q_i - dmin*mn_j          (q_i in [0,15])
;   dot  += xs_j * ( d*sc_j * sum(q_i*xq_i) - dmin*mn_j * sum(xq_i) )
;
; API:
;   gguf_q4k_dot_row(row rdi, K rsi, xq rdx, xs rcx, xsum r8) -> xmm0
;   gguf_q4k_gemv(W rdi, K rsi, M rdx, xq rcx, xs r8, xsum r9, y stack?)
;     -> void; y = M fp32 at [rsp+8] (7th arg)
; K % 256 == 0. Row stride = K*9/16 bytes.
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

global gguf_q4k_dot_row, gguf_q4k_gemv

section .rodata
align 16
q4k_mask0f: times 16 db 0x0F
q4k_ones16: times 8  dw 1
%if AVX1
f16_sign_mask: times 4 dd 0x00008000
f16_magic:     times 4 dd 0x77800000
%endif

section .text

; ---------------------------------------------------------------------------
; Q4K_SUB j, xoff, qA, qB — one 32-weight sub-block dot into xmm0 (lane0)
;   %1 = j (0..7), %2 = xq byte offset in this superblock, %3/%4 = q xmm pair
; Clobbers: xmm5-xmm15 except xmm0,xmm1,xmm2; eax,ecx,edx,ebx,ebp,r8d
; ---------------------------------------------------------------------------
%macro Q4K_SUB 4
    ; ---- integer dot: dotq = sum(q_i * xq_i), q unsigned 0..15 ----
    vmovdqu xmm11, [r10 + %2]
    vmovdqu xmm12, [r10 + %2 + 16]
    vpmaddubsw xmm11, %3, xmm11
    vpmaddubsw xmm12, %4, xmm12
    vpmaddwd  xmm11, xmm11, [q4k_ones16]
    vpmaddwd  xmm12, xmm12, [q4k_ones16]
    vpaddd    xmm11, xmm11, xmm12
    vpshufd   xmm12, xmm11, 0x4E
    vpaddd    xmm11, xmm11, xmm12
    vpshufd   xmm12, xmm11, 0xB1
    vpaddd    xmm11, xmm11, xmm12
    vmovd     eax, xmm11               ; dotq
    mov       ecx, [r12 + (%1)*4]        ; sumx
    ; ---- 6-bit scale/min decode (get_scale_min_k4) ----
%if (%1) < 4
    movzx     ebx, byte [r9 + 4 + (%1)]  ; sc = b[j] & 63
    and       ebx, 63
    movzx     ebp, byte [r9 + 8 + (%1)]  ; mn = b[j+4] & 63
    and       ebp, 63
%else
    movzx     ebx, byte [r9 + (%1) + 8]  ; sc = (b[j+4]&15)|((b[j-4]>>6)<<4)
    and       ebx, 15
    movzx     r8d, byte [r9 + (%1)]
    shr       r8d, 6
    shl       r8d, 4
    or        ebx, r8d
    and       ebx, 63
    movzx     ebp, byte [r9 + (%1) + 8]  ; mn = (b[j+4]>>4)|((b[j]>>6)<<4)
    shr       ebp, 4
    movzx     r8d, byte [r9 + 4 + (%1)]
    shr       r8d, 6
    shl       r8d, 4
    or        ebp, r8d
    and       ebp, 63
%endif
    ; ---- fp combine: acc += xs*(d*sc*dotq - dmin*mn*sumx) ----
    vmovd     xmm5, ebx
    cvtdq2ps  xmm5, xmm5
    mulss     xmm5, xmm1               ; d * sc
    movss     xmm7, [r11 + (%1)*4]        ; xs_j
    mulss     xmm5, xmm7                ; xs*d*sc = m1
    vmovd     xmm6, eax
    cvtdq2ps  xmm6, xmm6
    mulss     xmm6, xmm5                ; m1 * dotq
    addss     xmm0, xmm6
    vmovd     xmm5, ebp
    cvtdq2ps  xmm5, xmm5
    mulss     xmm5, xmm2                ; dmin * mn
    mulss     xmm5, xmm7                ; xs*dmin*mn = m2
    vmovd     xmm6, ecx
    cvtdq2ps  xmm6, xmm6
    mulss     xmm6, xmm5                ; m2 * sumx
    subss     xmm0, xmm6
%endmacro

; ---------------------------------------------------------------------------
; Q4K_GROUP g — one 32-byte qs group -> sub-blocks j=2g (lo), j=2g+1 (hi)
; ---------------------------------------------------------------------------
%macro Q4K_GROUP 1
    vmovdqu   xmm5, [r9 + 16 + %1*32]
    vmovdqu   xmm6, [r9 + 16 + %1*32 + 16]
    ; derive both nibble planes before any SUB (SUB clobbers xmm5-7)
    movdqa    xmm7, xmm5
    pand      xmm7, [q4k_mask0f]        ; lo nibbles -> sub-block 2g
    movdqa    xmm8, xmm6
    pand      xmm8, [q4k_mask0f]
    movdqa    xmm9, xmm5
    vpsrlw    xmm9, xmm9, 4
    pand      xmm9, [q4k_mask0f]        ; hi nibbles -> sub-block 2g+1
    movdqa    xmm10, xmm6
    vpsrlw    xmm10, xmm10, 4
    pand      xmm10, [q4k_mask0f]
    Q4K_SUB   %1*2, %1*64, xmm7, xmm8
    Q4K_SUB   %1*2+1, %1*64+32, xmm9, xmm10
%endmacro

; ---------------------------------------------------------------------------
; float gguf_q4k_dot_row(rdi=row, rsi=K, rdx=xq, rcx=xs, r8=xsum)
; ---------------------------------------------------------------------------
gguf_q4k_dot_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r9, rdi                        ; row cursor
    mov r10, rdx                       ; xq cursor
    mov r11, rcx                       ; xs cursor
    mov r12, r8                        ; xsum cursor
    shr rsi, 8                         ; n_sbs = K / 256
    mov r13, rsi
    vxorps xmm0, xmm0, xmm0
.sb:
    test r13, r13
    jz .done
    ; d, dmin -> xmm1, xmm2 (lane0 fp32)
    movzx eax, word [r9]
    vmovd xmm3, eax
    CVTPH2PS4 xmm3, xmm4
    movaps xmm1, xmm3
    movzx eax, word [r9+2]
    vmovd xmm3, eax
    CVTPH2PS4 xmm3, xmm4
    movaps xmm2, xmm3
    Q4K_GROUP 0
    Q4K_GROUP 1
    Q4K_GROUP 2
    Q4K_GROUP 3
    add r9, 144
    add r10, 256
    add r11, 32
    add r12, 32
    dec r13
    jmp .sb
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; void gguf_q4k_gemv(rdi=W, rsi=K, rdx=M, rcx=xq, r8=xs, r9=xsum, [rsp+8]=y)
; ---------------------------------------------------------------------------
gguf_q4k_gemv:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                        ; slots: xq, xs, xsum (dot_row clobbers arg regs)
    mov [rsp], rcx
    mov [rsp+8], r8
    mov [rsp+16], r9
    mov rbp, rsi                       ; K
    ; row_bytes = K*9/16 = K/16*9
    mov rax, rsi
    shr rax, 4
    imul rax, rax, 9                   ; row stride
    mov rbx, rax
    mov r12, rdi                       ; W cursor
    mov r13, rdx                       ; M counter
    mov r14, [rsp+80]                  ; y (entry rsp+8; now rsp = entry-72)
.row:
    test r13, r13
    jz .out
    mov rdi, r12
    mov rsi, rbp
    mov rdx, [rsp]
    mov rcx, [rsp+8]
    mov r8, [rsp+16]
    call gguf_q4k_dot_row
    movss [r14], xmm0
    add r14, 4
    add r12, rbx
    dec r13
    jmp .row
.out:
    add rsp, 24
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
