; ============================================================================
; q6k.asm — GGUF-native Q6_K row dot product x Q8_0 activations
;
; Weight layout (GGUF block_q6_K, 210 bytes per 256 weights):
;   [0:128]   ql int8   [128:192] qh int8   [192:208] sc int8 x16
;   [208:210] fp16 d
; Per half h (128 weights): ql[h*64:+64], qh[128+h*32:+32], sc[192+h*8:+8].
; Four 32-weight groups per half:
;   A: ql[+0:32] lo-nib, qh bits0-1, sc[0..1]   -> weights h*128+0..31
;   B: ql[+32:64] lo-nib, qh bits2-3, sc[2..3]  -> weights h*128+32..63
;   C: ql[+0:32] hi-nib, qh bits4-5, sc[4..5]   -> weights h*128+64..95
;   D: ql[+32:64] hi-nib, qh bits6-7, sc[6..7]  -> weights h*128+96..127
; q (0..63) = nibble | (qh_field << 4); w = d * sc * (q - 32), sc int8.
; Each 32-weight group splits at weight 16: lv<16 -> sc[2v], lv>=16 -> sc[2v+1].
;
; Activations (Q8_0): xq int8[K], xs fp32[K/32], xsum16 int32[K/16]
; (per-16 sums of xq codes; Q6_K scale groups are 16 weights wide).
;
; API:
;   gguf_q6k_dot_row(row rdi, K rsi, xq rdx, xs rcx, xsum16 r8) -> xmm0
;   gguf_q6k_gemv(W rdi, K rsi, M rdx, xq rcx, xs r8, xsum16 r9, y [stack])
; K % 256 == 0. Row stride = K*210/256 bytes.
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

global gguf_q6k_dot_row, gguf_q6k_gemv

section .rodata
align 16
q6k_mask0f: times 16 db 0x0F
q6k_mask03: times 16 db 0x03
q6k_ones16: times 8  dw 1
%if AVX1
f16_sign_mask: times 4 dd 0x00008000
f16_magic:     times 4 dd 0x77800000
%endif

section .text

; ---------------------------------------------------------------------------
; Q6K_W16 qh_xmm, ql_xmm, plane, sh, xoff, sumx_idx, sc_off
;   Accumulate one 16-weight group's term into xmm0:
;     xmm0 += xmm13 * sc * (dotq - 32*sumx)      (all integer T, then cvt)
;   xmm13 must hold xs_block * d on entry (set by Q6K_QV).
;   plane: 0 = low nibble of ql, 1 = high nibble
;   sh: qh bit shift (0,2,4,6); xoff: byte offset into the 256 xq of this sb
;   sumx_idx: index into xsum16 (i32); sc_off: byte offset from row start
; Clobbers: xmm6-xmm12, eax, ecx, edx
; ---------------------------------------------------------------------------
%macro Q6K_W16 7
    movdqa    xmm6, %2                     ; ql copy
%if %3 == 1
    vpsrlw    xmm6, xmm6, 4                 ; per-byte high nibble -> low
    pand      xmm6, [q6k_mask0f]
%else
    pand      xmm6, [q6k_mask0f]
%endif
    movdqa    xmm7, %1                     ; qh copy
%if %4 != 0
    vpsrlw    xmm7, xmm7, %4                ; field -> bits0-1 (leak masked by &3)
%endif
    pand      xmm7, [q6k_mask03]
    vpsllw    xmm7, xmm7, 4                 ; field << 4 -> bits4-5
    por       xmm6, xmm7                    ; q = nibble | field<<4 (0..63)
    vmovdqu   xmm9, [r10 + %5]              ; xq[16]
    vpmaddubsw xmm6, xmm6, xmm9             ; u8 q x s8 xq -> 8xi16
    vpmaddwd  xmm6, xmm6, [q6k_ones16]      ; -> 4xi32
    vpshufd   xmm10, xmm6, 0x4E
    vpaddd    xmm6, xmm6, xmm10
    vpshufd   xmm10, xmm6, 0xB1
    vpaddd    xmm6, xmm6, xmm10
    vmovd     eax, xmm6                     ; dotq
    mov       ecx, [r12 + (%6)*4]           ; sumx16
    imul      ecx, ecx, 32
    sub       eax, ecx                      ; T = dotq - 32*sumx (int)
    vmovd     xmm6, eax
    cvtdq2ps  xmm6, xmm6
    movsx     edx, byte [r9 + %7]           ; sc (int8)
    vmovd     xmm7, edx
    cvtdq2ps  xmm7, xmm7
    mulss     xmm6, xmm7                    ; sc*T
    mulss     xmm6, xmm13                   ; *xs*d
    addss     xmm0, xmm6
%endmacro

; ---------------------------------------------------------------------------
; Q6K_QV plane, sh, v_w, xs_idx, xoff, sumx_base, sc_off, ql0, ql1, qh0, qh1
;   One 32-weight group = two 16-weight halves sharing xs and d.
;   v_w: weight-group index within half (0=A,1=B,2=C,3=D) for xoff/xsum/xs
; ---------------------------------------------------------------------------
%macro Q6K_QV 11
    vmovss    xmm13, [r11 + (%4)*4]         ; xs[v_w]
    mulss     xmm13, xmm1                   ; * d
    Q6K_W16   %10, %8,  %1, %2, %5,     %6,     %7
    Q6K_W16   %11, %9,  %1, %2, %5 + 16, %6 + 1, %7 + 1
%endmacro

; ---------------------------------------------------------------------------
; float gguf_q6k_dot_row(rdi=row, rsi=K, rdx=xq, rcx=xs, r8=xsum16)
; ---------------------------------------------------------------------------
gguf_q6k_dot_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov r9, rdi                        ; row cursor
    mov r10, rdx                       ; xq cursor
    mov r11, rcx                       ; xs cursor
    mov r12, r8                        ; xsum16 cursor
    shr rsi, 8                         ; n_sbs = K / 256
    mov r13, rsi
    vxorps xmm0, xmm0, xmm0
.sb:
    test r13, r13
    jz .done
    ; d fp16 -> xmm1 (lane0 fp32)
    movzx eax, word [r9 + 208]
    vmovd xmm3, eax
    CVTPH2PS4 xmm3, xmm4
    movaps xmm1, xmm3
    ; ---- half 0: weights 0..127 ----
    vmovdqu xmm14, [r9 + 128]              ; QH0 (lv 0..15)
    vmovdqu xmm15, [r9 + 144]              ; QH1 (lv 16..31)
    vmovdqu xmm2,  [r9]                    ; QLA0
    vmovdqu xmm3,  [r9 + 16]               ; QLA1
    ; A: v_w=0, plane lo, sh 0, sc_off 192+0
    Q6K_QV 0, 0, 0, 0,  0,  0,  192, xmm2, xmm3, xmm14, xmm15
    ; C: v_w=2, plane hi, sh 4, sc_off 192+4
    Q6K_QV 1, 4, 2, 2, 64, 4,  196, xmm2, xmm3, xmm14, xmm15
    vmovdqu xmm4, [r9 + 32]                ; QLB0
    vmovdqu xmm5, [r9 + 48]                ; QLB1
    ; B: v_w=1, plane lo, sh 2, sc_off 192+2
    Q6K_QV 0, 2, 1, 1, 32, 2,  194, xmm4, xmm5, xmm14, xmm15
    ; D: v_w=3, plane hi, sh 6, sc_off 192+6
    Q6K_QV 1, 6, 3, 3, 96, 6,  198, xmm4, xmm5, xmm14, xmm15
    ; ---- half 1: weights 128..255 ----
    vmovdqu xmm14, [r9 + 160]              ; QH0
    vmovdqu xmm15, [r9 + 176]              ; QH1
    vmovdqu xmm2,  [r9 + 64]               ; QLA0
    vmovdqu xmm3,  [r9 + 80]               ; QLA1
    ; A: v_w=0 -> global v_w=4
    Q6K_QV 0, 0, 4, 4, 128, 8,  200, xmm2, xmm3, xmm14, xmm15
    ; C: v_w=2 -> global 6
    Q6K_QV 1, 4, 6, 6, 192, 12, 204, xmm2, xmm3, xmm14, xmm15
    vmovdqu xmm4, [r9 + 96]                ; QLB0
    vmovdqu xmm5, [r9 + 112]               ; QLB1
    ; B: v_w=1 -> global 5
    Q6K_QV 0, 2, 5, 5, 160, 10, 202, xmm4, xmm5, xmm14, xmm15
    ; D: v_w=3 -> global 7
    Q6K_QV 1, 6, 7, 7, 224, 14, 206, xmm4, xmm5, xmm14, xmm15
    add r9, 210
    add r10, 256
    add r11, 32
    add r12, 64                           ; 16 i32 xsum16 per superblock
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
; void gguf_q6k_gemv(rdi=W, rsi=K, rdx=M, rcx=xq, r8=xs, r9=xsum16, [rsp+8]=y)
; ---------------------------------------------------------------------------
gguf_q6k_gemv:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub rsp, 24                        ; slots: xq, xs, xsum16
    mov [rsp], rcx
    mov [rsp+8], r8
    mov [rsp+16], r9
    mov rbp, rsi                       ; K
    ; row_bytes = K*210/256 = K/256*210 = K*105/128
    mov rax, rsi
    shr rax, 7                         ; K/128
    imul rax, rax, 105                 ; row stride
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
    call gguf_q6k_dot_row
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
