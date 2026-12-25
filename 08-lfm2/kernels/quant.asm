; ============================================================================
; quant.asm — activation quantization + Q6_K row dequantization
;
;   quantize_q8(rdi=x f32, rsi=K, rdx=buf)   K % 32 == 0
;     buf layout (32-byte aligned):
;       +0          xq     i8[K]
;       +K          xs     f32[K/32]
;       +K+xs_sz    xsum32 i32[K/32]
;       +...        xsum16 i32[K/16]
;     scale = maxabs/127, codes = rint(x*127/maxabs) in [-127,127]
;     (matches oracle quantize_x_q8_0 / quantize_x_q8_0_to)
;
;   dequant_q6k_row(rdi=row, rsi=K, rdx=out f32[K])
;     scalar port of oracle dequant_rows_q6k for one row (K%256==0)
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

global quantize_q8, dequant_q6k_row

section .rodata
align 16
q_abs_mask: dd 0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff
q_127f:     dd 127.0
q_inv127:   dd 0.0078740157480315    ; 1/127
q_2m24:     dd 0x33800000            ; 2^-24
align 16
q_sign128:  dd 0x80000000,0,0,0

section .text

; ---------------------------------------------------------------------------
; void quantize_q8(rdi=x, rsi=K, rdx=buf)
; regs: rbx=x rbp=K r12=buf(xq) r13=xs r14=xsum32 r15=xsum16 r10=nb
; ---------------------------------------------------------------------------
quantize_q8:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi
    mov rbp, rsi
    mov r12, rdx                        ; xq base
    ; xs = buf + K ; nb = K/32
    mov rax, rbp
    shr rax, 5
    mov r10d, eax                       ; nb
    lea r13, [r12+rbp]                  ; xs = buf + K (K%32==0 -> 16B aligned)
    ; xsum32 = xs + nb*4 ; xsum16 = xsum32 + nb*4
    lea r14, [r13+rax*4]
    lea r15, [r14+rax*4]
    xor r9d, r9d                        ; b
    mov rdx, rbx                        ; &x[b*32]
    mov r8, r12                         ; &xq[b*32]
.blk:
    cmp r9d, r10d
    jae .done
    ; ---- maxabs over 32 elems ----
    vmovups xmm1, [rdx]
    vmovups xmm2, [rdx+16]
    vmovups xmm3, [rdx+32]
    vmovups xmm4, [rdx+48]
    vmovups xmm5, [rdx+64]
    vmovups xmm6, [rdx+80]
    vmovups xmm7, [rdx+96]
    vmovups xmm8, [rdx+112]
    vandps xmm1, xmm1, [q_abs_mask]
    vandps xmm2, xmm2, [q_abs_mask]
    vandps xmm3, xmm3, [q_abs_mask]
    vandps xmm4, xmm4, [q_abs_mask]
    vandps xmm5, xmm5, [q_abs_mask]
    vandps xmm6, xmm6, [q_abs_mask]
    vandps xmm7, xmm7, [q_abs_mask]
    vandps xmm8, xmm8, [q_abs_mask]
    vmaxps xmm1, xmm1, xmm2
    vmaxps xmm3, xmm3, xmm4
    vmaxps xmm5, xmm5, xmm6
    vmaxps xmm7, xmm7, xmm8
    vmaxps xmm1, xmm1, xmm3
    vmaxps xmm5, xmm5, xmm7
    vmaxps xmm1, xmm1, xmm5
    vmovhlps xmm2, xmm1, xmm1
    vmaxps xmm1, xmm1, xmm2
    vshufps xmm2, xmm1, xmm1, 0x55
    vmaxss xmm1, xmm1, xmm2            ; xmm1 = maxabs
    ; scale = maxabs/127 -> xs[b]   (div, not mul-recip: match oracle rounding)
    vdivss xmm2, xmm1, [q_127f]
    vmovss [r13+r9*4], xmm2
    ; inv = maxabs>0 ? 127/maxabs : 0  -> xmm3 lane0
    vxorps xmm3, xmm3, xmm3
    vucomiss xmm1, xmm3
    jbe .zero
    vmovss xmm3, [q_127f]
    vdivss xmm3, xmm3, xmm1
.zero:
    ; ---- 32 elems: code, clamp, store byte, accumulate sums ----
    xor ecx, ecx                        ; i
    xor r11d, r11d                      ; sum32
    xor edi, edi                        ; sum16_0 (i<16)
    xor esi, esi                        ; sum16_1 (i>=16)
.el:
    cmp ecx, 32
    jae .eblk
    vmovss xmm5, [rdx+rcx*4]
    vmulss xmm5, xmm5, xmm3
    vcvtss2si eax, xmm5                 ; rint (MXCSR nearest)
    cmp eax, 127
    jle .c1
    mov eax, 127
    jmp .c2
.c1:
    cmp eax, -127
    jge .c2
    mov eax, -127
.c2:
    mov [r8+rcx], al                    ; xq[b*32+i]
    add r11d, eax
    test ecx, 16
    jnz .s1
    add edi, eax
    jmp .en
.s1:
    add esi, eax
.en:
    inc ecx
    jmp .el
.eblk:
    mov [r14+r9*4], r11d                ; xsum32[b]
    mov [r15+r9*8], edi                 ; xsum16[2b]
    mov [r15+r9*8+4], esi               ; xsum16[2b+1]
    add rdx, 128
    add r8, 32
    inc r9d
    jmp .blk
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; f16_to_f32: ax = fp16 -> xmm0 f32 (exact, incl. subnormals)
; ---------------------------------------------------------------------------
f16_to_f32:
    movzx ecx, ax
    mov edx, ecx
    and edx, 0x8000
    shl edx, 16                         ; sign -> bit31
    mov esi, ecx
    shr esi, 10
    and esi, 31                         ; exp
    and ecx, 1023                       ; mant
    test esi, esi
    jz .sub
    lea eax, [esi+112]
    shl eax, 23
    mov esi, ecx
    shl esi, 13
    or  eax, esi
    or  eax, edx
    vmovd xmm0, eax
    ret
.sub:
    test ecx, ecx
    jz .szero
    cvtsi2ss xmm0, ecx                  ; mant * 2^-24
    vmulss xmm0, xmm0, [q_2m24]
    test edx, edx
    jz .sret
    vxorps xmm0, xmm0, [q_sign128]
.sret:
    ret
.szero:
    vmovd xmm0, edx                     ; +-0
    ret

; ---------------------------------------------------------------------------
; dequant_q6k_row(rdi=row, rsi=K, rdx=out)
; Scalar port of oracle dequant_rows_q6k. Per 256-superblock:
;   d fp16 @ +208 ; halves h=0,1:
;     ql @ h*64, qh @ 128+h*32, sc @ 192+h*8 (int8)
;   groups g=0..3 per half: A(q l nib, sh0, sc 2g), B(lo, sh2), C(hi, sh4), D(hi, sh6)
;   ql_off = (g&1)*32 ; lv 0..31 ; weight = half*128 + g*32 + lv
;   w = d * sc[2g + (lv>=16)] * (q - 32)
; ---------------------------------------------------------------------------
; Q6_K group decode, unrolled. Params:
;   %1 ql byte offset (0 or 32), %2 nibble hi? (0=lo,1=hi), %3 qh shift,
;   %4 dsc stack byte offset (8*g), %5 weight byte offset (128*g)
%macro Q6KG 5
    lea     r8, [r15+%1]
    xor     r13d, r13d
%%lv:
    cmp     r13d, 32
    jae     %%gdone
    movzx   eax, byte [r8+r13]
%if %2
    shr     eax, 4
%else
    and     eax, 15
%endif
    movzx   edx, byte [rdi+r13]
    shr     edx, %3
    and     edx, 3
    shl     edx, 4
    or      eax, edx                     ; q = nib | field<<4
    sub     eax, 32                      ; q-32
    cvtsi2ss xmm0, eax
    cmp     r13d, 16
    jb      %%losc
    vmulss  xmm0, xmm0, [rsp+%4+4]       ; dsc[2g+1]
    jmp     %%st
%%losc:
    vmulss  xmm0, xmm0, [rsp+%4]         ; dsc[2g]
%%st:
    vmovss  [rsi+%5+r13*4], xmm0
    inc     r13d
    jmp     %%lv
%%gdone:
%endmacro

; regs: rbx=row rbp=n_sbs r12=out r13=lv r14=half
;       r15=ql_h rdi=qh_h rsi=wbase rdx=sc_h
;       xmm1=d ; [rsp+0..32)=dsc[8]
dequant_q6k_row:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    sub     rsp, 56
    mov     rbx, rdi                        ; row
    mov     rbp, rsi                        ; K
    mov     r12, rdx                        ; out
    shr     rbp, 8                          ; n_sbs
.sb:
    test    rbp, rbp
    jz      .done
    movzx   eax, word [rbx+208]
    call    f16_to_f32                     ; xmm0 = d
    movaps  xmm1, xmm0                     ; xmm1 = d
    xor     r14d, r14d                     ; half
.half:
    cmp     r14d, 2
    jae     .nextsb
    ; r15 = row + half*64 ; rdi = row+128+half*32 ; rdx = row+192+half*8
    mov     eax, r14d
    shl     eax, 6
    lea     r15, [rbx+rax]
    mov     eax, r14d
    shl     eax, 5
    lea     rdi, [rbx+rax+128]
    mov     eax, r14d
    shl     eax, 3
    lea     rdx, [rbx+rax+192]
    mov     eax, r14d
    shl     eax, 9                           ; half*512B = half*128 f32 elems
    lea     rsi, [r12+rax]                 ; wbase = out + half*128
    ; dsc[i] = d * sc[i], i=0..7
    xor     ecx, ecx
.dsc:
    cmp     ecx, 8
    jae     .dscd
    movsx   eax, byte [rdx+rcx]
    cvtsi2ss xmm0, eax
    vmulss  xmm0, xmm0, xmm1
    vmovss  [rsp+rcx*4], xmm0
    inc     ecx
    jmp     .dsc
.dscd:
    Q6KG    0,  0, 0, 0,  0                   ; A: lo nib, sh0, woff 0
    Q6KG    32, 0, 2, 8,  128                 ; B: lo nib, sh2, woff 32
    Q6KG    0,  1, 4, 16, 256                 ; C: hi nib, sh4, woff 64
    Q6KG    32, 1, 6, 24, 384                 ; D: hi nib, sh6, woff 96
    inc     r14d
    jmp     .half
.nextsb:
    add     rbx, 210
    add     r12, 1024                        ; 256 f32 elems per superblock
    dec     rbp
    jmp     .sb
.done:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
