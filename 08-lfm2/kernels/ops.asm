; ============================================================================
; ops.asm — scalar/SSE f32 ops for the LFM2 decode loop
;
; Custom ABI: GP args rdi,rsi,rdx,rcx,r8,r9; fp args/results in xmm0+.
;
;   f32_exp(xmm0) -> xmm0                  exp(x), clamped to [-87,88]
;   f32_log(xmm0) -> xmm0                  ln(x), x > 0
;   sincos_f64(xmm0=f64 angle) -> xmm0=f32 cos, xmm1=f32 sin
;   f32_sigmoid(xmm0) -> xmm0              1/(1+exp(-x))
;   rmsnorm_f32(rdi=x, rsi=w, rdx=n, rcx=out, xmm0=eps)
;   rope_heads_f32(rdi=x, rsi=n_heads, rdx=head_dim, rcx=n_rot,
;                   r8=cos_tbl f32[n_rot], r9=sin_tbl f32[n_rot])  in-place
;   softmax_f32(rdi=x, rsi=n)              in-place
;   silu_mul_f32(rdi=g, rsi=u, rdx=out, rcx=n)   out = silu(g)*u
;   vec_add_f32(rdi=dst, rsi=src, rdx=n)   dst += src
;   gemv_f32(rdi=W, rsi=K, rdx=M, rcx=x, r8=y)   y[j] = dot(W[j*K..], x)
;   conv3_f32(rdi=bx, rsi=st, rdx=w, rcx=out, r8=ne)
;       st = 2*ne state rows [older(t-2), newer(t-1)]; w = ne*3 f32
;       out[c] = st0*w0 + st1*w1 + bx*w2 ; then st <- [st1, bx]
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

global f32_exp, f32_log, sincos_f64, f32_sigmoid

global rmsnorm_f32, rope_heads_f32, softmax_f32
global silu_mul_f32, vec_add_f32, gemv_f32, conv3_f32

section .rodata
align 16
rc_log2e:   dd 1.4426950408889634
rc_l2h:     dd 0.693359375               ; ln2 hi (cephes split)
rc_l2l:     dd -2.12194440e-4            ; ln2 lo
rc_exp_5:   dd 1.9841269841269841e-4     ; 1/5040
rc_exp_4:   dd 1.3888888888888889e-3     ; 1/720
rc_exp_3:   dd 8.3333333333333332e-3     ; 1/120
rc_exp_2:   dd 4.1666666666666664e-2     ; 1/24
rc_exp_1:   dd 1.6666666666666667e-1     ; 1/6
rc_exp_0:   dd 5.0000000000000000e-1     ; 1/2
rc_one:     dd 1.0
rc_half:    dd 0.5
rc_88:      dd 88.0
rc_m87:     dd -87.0
rc_bias127: times 4 dd 127
align 16
rc_sign:    dd 0x80000000,0x80000000,0x80000000,0x80000000
rc_abs:     dd 0x7fffffff,0,0x7fffffff,0
; ---- f32_log ----
rc_sqrt2:   dd 1.4142135623730951
rc_ln2:     dd 0.6931471805599453
rc_lg6:     dd 7.6923076923076923e-2    ; 1/13
rc_lg5:     dd 9.0909090909090909e-2    ; 1/11
rc_lg4:     dd 1.1111111111111111e-1    ; 1/9
rc_lg3:     dd 1.4285714285714286e-1    ; 1/7
rc_lg2:     dd 2.0000000000000000e-1    ; 1/5
rc_lg1:     dd 3.3333333333333333e-1    ; 1/3
; ---- sincos f32 polys on u = r^2, r in [-pi/4,pi/4] ----
; sinp = r + r*u*S(u); S = -1/6 + u*(1/120 + u*(-1/5040 + u*(1/362880
;        + u*(-1/39916800 + u*(1/6227020800 + u*(-1/1307674368000
;        + u*(1/355687428096000)))))))
rc_s7: dd  2.8114572543455208e-12      ;  1/17!
rc_s6: dd -7.6471637318198164e-10      ; -1/15!
rc_s5: dd  1.6059043836821613e-08      ;  1/13!
rc_s4: dd -2.5052108385441717e-07      ; -1/11!
rc_s3: dd  2.7557319223985891e-06      ;  1/9!  (1/362880)
rc_s2: dd -1.9841269841269841e-04      ; -1/7!  (1/5040)
rc_s1: dd  8.3333333333333332e-03      ;  1/5!  (1/120)
rc_s0: dd -1.6666666666666667e-01      ; -1/3!  (1/6)
; cosp = 1 + u*C(u); C = -1/2 + u*(1/24 + u*(-1/720 + u*(1/40320
;        + u*(-1/3628800 + u*(1/479001600 + u*(-1/87178291200))))))
rc_c6: dd -1.1470745597729725e-11      ; -1/14!
rc_c5: dd  2.0876756987868099e-09      ;  1/12!
rc_c4: dd -2.7557319223985891e-07      ; -1/10!
rc_c3: dd  2.4801587301587302e-05      ;  1/8!
rc_c2: dd -1.3888888888888889e-03      ; -1/6!  (1/720)
rc_c1: dd  4.1666666666666664e-02      ;  1/4!  (1/24)
rc_c0: dd -5.0000000000000000e-01      ; -1/2!

; ---- f64 constants for sincos range reduction ----
section .rodata
align 16
rd_invpio2: dq 0.63661977236758134308   ; 2/pi
rd_pio2_1:  dq 1.57079632673412561417e+00
rd_pio2_1t: dq 6.07710050650619224932e-11
rd_pio2_2:  dq 6.07710050630396597660e-11
rd_pio2_3t: dq 2.02226624879595063154e-21

section .text

; ---------------------------------------------------------------------------
; float f32_exp(float x)  -- xmm0 in/out (lane0)
; ---------------------------------------------------------------------------
f32_exp:
    movss xmm1, [rc_88]
    vminss xmm0, xmm0, xmm1
    movss xmm1, [rc_m87]
    vmaxss xmm0, xmm0, xmm1
    vmulss xmm1, xmm0, [rc_log2e]
    vcvtps2dq xmm2, xmm1               ; n i32 lane0
    movdqa xmm3, xmm2
    cvtdq2ps xmm3, xmm3                ; n f32
    vmulss xmm4, xmm3, [rc_l2h]
    vsubss xmm4, xmm0, xmm4            ; x - n*L2H
    vmulss xmm5, xmm3, [rc_l2l]
    vsubss xmm4, xmm4, xmm5            ; r
    movss xmm5, [rc_exp_5]
    vmulss xmm5, xmm5, xmm4
    vaddss xmm5, xmm5, [rc_exp_4]
    vmulss xmm5, xmm5, xmm4
    vaddss xmm5, xmm5, [rc_exp_3]
    vmulss xmm5, xmm5, xmm4
    vaddss xmm5, xmm5, [rc_exp_2]
    vmulss xmm5, xmm5, xmm4
    vaddss xmm5, xmm5, [rc_exp_1]
    vmulss xmm5, xmm5, xmm4
    vaddss xmm5, xmm5, [rc_exp_0]
    vmulss xmm6, xmm4, xmm4            ; r^2
    vmulss xmm6, xmm6, xmm5            ; r^2*C
    vaddss xmm6, xmm6, xmm4            ; + r
    vaddss xmm0, xmm6, [rc_one]        ; + 1
    vpaddd xmm2, xmm2, [rc_bias127]    ; n+127
    vpslld xmm2, xmm2, 23
    vmulss xmm0, xmm0, xmm2            ; * 2^n
    ret

; ---------------------------------------------------------------------------
; float f32_log(float x)  -- xmm0 in/out, x > 0
; ---------------------------------------------------------------------------
f32_log:
    vmovd eax, xmm0
    mov ecx, eax
    shr ecx, 23
    and ecx, 0xFF
    sub ecx, 127                       ; e
    and eax, 0x007FFFFF
    or  eax, 0x3F800000                ; m in [1,2)
    vmovd xmm1, eax
    vcomiss xmm1, [rc_sqrt2]
    jbe .noadj
    vmulss xmm1, xmm1, [rc_half]
    inc ecx
.noadj:
    movaps xmm2, xmm1
    vsubss xmm2, xmm2, [rc_one]        ; m-1
    movaps xmm3, xmm1
    vaddss xmm3, xmm3, [rc_one]        ; m+1
    vdivss xmm2, xmm2, xmm3            ; f = (m-1)/(m+1)
    vmulss xmm3, xmm2, xmm2            ; u = f^2
    movss xmm4, [rc_lg6]
    vmulss xmm4, xmm4, xmm3
    vaddss xmm4, xmm4, [rc_lg5]
    vmulss xmm4, xmm4, xmm3
    vaddss xmm4, xmm4, [rc_lg4]
    vmulss xmm4, xmm4, xmm3
    vaddss xmm4, xmm4, [rc_lg3]
    vmulss xmm4, xmm4, xmm3
    vaddss xmm4, xmm4, [rc_lg2]
    vmulss xmm4, xmm4, xmm3
    vaddss xmm4, xmm4, [rc_lg1]
    vmulss xmm4, xmm4, xmm3
    vaddss xmm4, xmm4, [rc_one]        ; S(u)
    vmulss xmm4, xmm4, xmm2            ; f*S
    vaddss xmm4, xmm4, xmm4            ; 2f*S = log(m)
    movd xmm5, ecx
    cvtdq2ps xmm5, xmm5
    vmulss xmm5, xmm5, [rc_ln2]
    vaddss xmm0, xmm4, xmm5
    ret

; ---------------------------------------------------------------------------
; sincos_f64: xmm0 = f64 angle -> xmm0 = f32 cos, xmm1 = f32 sin
; ---------------------------------------------------------------------------
sincos_f64:
    vmulsd xmm2, xmm0, [rd_invpio2]
    vcvtpd2dq xmm3, xmm2               ; m = round(x*2/pi), i32 lane0
    vmovd eax, xmm3
    movd xmm4, eax
    cvtdq2pd xmm4, xmm4                ; m as f64
    vmulsd xmm5, xmm4, [rd_pio2_1]
    vsubsd xmm5, xmm0, xmm5
    vmulsd xmm6, xmm4, [rd_pio2_1t]
    vsubsd xmm5, xmm5, xmm6
    vmulsd xmm6, xmm4, [rd_pio2_2]
    vsubsd xmm5, xmm5, xmm6
    vmulsd xmm6, xmm4, [rd_pio2_3t]
    vsubsd xmm5, xmm5, xmm6            ; r (f64, |r| <= pi/4)
    vcvtpd2ps xmm7, xmm5               ; r32 in lane0
    vmulss xmm8, xmm7, xmm7            ; u = r^2
    ; S(u) for sin
    movss xmm9, [rc_s7]
    vmulss xmm9, xmm9, xmm8
    vaddss xmm9, xmm9, [rc_s6]
    vmulss xmm9, xmm9, xmm8
    vaddss xmm9, xmm9, [rc_s5]
    vmulss xmm9, xmm9, xmm8
    vaddss xmm9, xmm9, [rc_s4]
    vmulss xmm9, xmm9, xmm8
    vaddss xmm9, xmm9, [rc_s3]
    vmulss xmm9, xmm9, xmm8
    vaddss xmm9, xmm9, [rc_s2]
    vmulss xmm9, xmm9, xmm8
    vaddss xmm9, xmm9, [rc_s1]
    vmulss xmm9, xmm9, xmm8
    vaddss xmm9, xmm9, [rc_s0]         ; S(u)
    vmulss xmm9, xmm9, xmm8            ; u*S
    vmulss xmm9, xmm9, xmm7            ; r*u*S
    vaddss xmm9, xmm9, xmm7            ; sinp (xmm9)
    ; C(u) for cos
    movss xmm10, [rc_c6]
    vmulss xmm10, xmm10, xmm8
    vaddss xmm10, xmm10, [rc_c5]
    vmulss xmm10, xmm10, xmm8
    vaddss xmm10, xmm10, [rc_c4]
    vmulss xmm10, xmm10, xmm8
    vaddss xmm10, xmm10, [rc_c3]
    vmulss xmm10, xmm10, xmm8
    vaddss xmm10, xmm10, [rc_c2]
    vmulss xmm10, xmm10, xmm8
    vaddss xmm10, xmm10, [rc_c1]
    vmulss xmm10, xmm10, xmm8
    vaddss xmm10, xmm10, [rc_c0]       ; C(u)
    vmulss xmm10, xmm10, xmm8          ; u*C
    vaddss xmm10, xmm10, [rc_one]      ; cosp (xmm10)
    ; select by q = m & 3
    and eax, 3
    cmp eax, 0
    je .q0
    cmp eax, 1
    je .q1
    cmp eax, 2
    je .q2
    ; q3: x = 3pi/2 + r -> sin = -cosp, cos = sinp
    vmovaps xmm1, xmm10
    vxorps xmm1, xmm1, [rc_sign]
    vmovaps xmm0, xmm9
    ret
.q0:                                    ; sin=sinp, cos=cosp
    vmovaps xmm0, xmm10
    vmovaps xmm1, xmm9
    ret
.q1:                                    ; x = pi/2 + r -> sin=cosp, cos=-sinp
    vmovaps xmm0, xmm9
    vxorps xmm0, xmm0, [rc_sign]
    vmovaps xmm1, xmm10
    ret
.q2:                                    ; x = pi + r -> sin=-sinp, cos=-cosp
    vmovaps xmm0, xmm10
    vxorps xmm0, xmm0, [rc_sign]
    vmovaps xmm1, xmm9
    vxorps xmm1, xmm1, [rc_sign]
    ret

; ---------------------------------------------------------------------------
; float f32_sigmoid(float x) -- xmm0 in/out
; ---------------------------------------------------------------------------
f32_sigmoid:
    vxorps xmm0, xmm0, [rc_sign]        ; -x
    call f32_exp                        ; e^-x
    vaddss xmm0, xmm0, [rc_one]         ; 1 + e^-x
    movss xmm1, [rc_one]
    vdivss xmm1, xmm1, xmm0
    vmovaps xmm0, xmm1
    ret

; ---------------------------------------------------------------------------
; rmsnorm_f32(rdi=x, rsi=w, rdx=n, rcx=out, xmm0=eps)
; out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]
; ---------------------------------------------------------------------------
rmsnorm_f32:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi
    mov r13, rdx
    ; sumsq
    vxorps xmm1, xmm1, xmm1             ; acc
    xor eax, eax
.lp:
    cmp rax, r13
    jae .hsum
    movups xmm2, [rbx+rax*4]
    vmulps xmm2, xmm2, xmm2
    vaddps xmm1, xmm1, xmm2
    add rax, 4
    jmp .lp
.hsum:
    ; horizontal sum of xmm1
    movaps xmm2, xmm1
    shufps xmm2, xmm1, 0x4E
    vaddps xmm2, xmm2, xmm1
    movaps xmm1, xmm2
    shufps xmm1, xmm1, 0xB1
    vaddss xmm1, xmm1, xmm2  ; lane0 = sum (n%4==0 assumed for K=2048 etc)
    ; mean = sum/n ; ss = sqrt(mean + eps); inv = 1/ss
    cvtsi2ss xmm2, r13d                 ; n as f32 (n < 2^31)
    vdivss xmm1, xmm1, xmm2
    vaddss xmm1, xmm1, xmm0             ; + eps
    vsqrtss xmm1, xmm1, xmm1
    movss xmm2, [rc_one]
    vdivss xmm1, xmm2, xmm1             ; inv (lane0)
    shufps xmm1, xmm1, 0                 ; broadcast inv to all lanes
    ; out[i] = x[i]*inv*w[i]
    xor eax, eax
.lp2:
    cmp rax, r13
    jae .done
    movups xmm2, [rbx+rax*4]
    vmulps  xmm2, xmm2, xmm1
    movups xmm3, [r12+rax*4]
    vmulps  xmm3, xmm3, xmm2
    movups [rcx+rax*4], xmm3
    add rax, 4
    jmp .lp2
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; rope_heads_f32(rdi=x, rsi=n_heads, rdx=head_dim, rcx=n_rot,
;                r8=cos, r9=sin)  -- x is [n_heads][head_dim], in-place
; NeoX half-split: for i < n_rot: (x[i], x[i+n_rot]) rotate by (cos_i,sin_i)
; ---------------------------------------------------------------------------
rope_heads_f32:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                        ; x
    mov r12, rsi                        ; n_heads
    mov r13, rdx                        ; head_dim
    mov r14, rcx                        ; n_rot
    xor r10d, r10d                      ; head idx
.head:
    cmp r10d, r12d
    jae .done
    mov rax, r10
    imul rax, r13
    lea r11, [rbx+rax*4]                ; pa = &h[0]
    lea rbp, [r11+r14*4]                ; pb = &h[n_rot]
    mov rcx, r8                         ; pcos
    mov rdx, r9                         ; psin
    xor r15d, r15d                      ; i
.i:
    cmp r15d, r14d
    jae .next_head
    movss xmm0, [r11]                   ; a = h[i]
    movss xmm1, [rbp]                   ; b = h[i+n_rot]
    movss xmm2, [rcx]                   ; cos_i
    movss xmm3, [rdx]                   ; sin_i
    movaps xmm4, xmm0
    vmulss xmm4, xmm4, xmm2
    movaps xmm5, xmm1
    vmulss xmm5, xmm5, xmm3
    vsubss xmm4, xmm4, xmm5  ; new a
    movaps xmm5, xmm1
    vmulss xmm5, xmm5, xmm2
    movaps xmm6, xmm0
    vmulss xmm6, xmm6, xmm3
    vaddss xmm5, xmm5, xmm6  ; new b
    movss  [r11], xmm4
    movss  [rbp], xmm5
    add r11, 4
    add rbp, 4
    add rcx, 4
    add rdx, 4
    inc r15d
    jmp .i
.next_head:
    inc r10d
    jmp .head
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; softmax_f32(rdi=x, rsi=n)  -- in-place, numerically stable
; ---------------------------------------------------------------------------
softmax_f32:
    push rbx
    push r12
    push r13
    mov rbx, rdi
    mov r12, rsi
    ; max
    movss xmm0, [rbx]
    xor eax, eax
    inc rax
.lpmax:
    cmp rax, r12
    jae .have_max
    movss xmm1, [rbx+rax*4]
    vmaxss xmm0, xmm0, xmm1
    inc rax
    jmp .lpmax
.have_max:
    vmovaps xmm8, xmm0                    ; max (f32_exp clobbers xmm0-6)
    ; exp(x - max), accumulate sum in xmm7
    vxorps xmm7, xmm7, xmm7               ; sum
    xor eax, eax
.lpexp:
    cmp rax, r12
    jae .have_sum
    movss xmm2, [rbx+rax*4]
    vsubss xmm2, xmm2, xmm8
    vmovaps xmm0, xmm2
    call f32_exp
    movss [rbx+rax*4], xmm0               ; store exp
    vaddss xmm7, xmm7, xmm0
    inc rax
    jmp .lpexp
.have_sum:
    ; inv = 1/sum ; scale all
    movss xmm2, [rc_one]
    vdivss xmm2, xmm2, xmm7  ; 1/sum
    xor eax, eax
.lpscale:
    cmp rax, r12
    jae .done
    movss xmm3, [rbx+rax*4]
    vmulss xmm3, xmm3, xmm2
    movss [rbx+rax*4], xmm3
    inc rax
    jmp .lpscale
.done:
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; silu_mul_f32(rdi=g, rsi=u, rdx=out, rcx=n)  out = (g*sigmoid(g))*u
; ---------------------------------------------------------------------------
silu_mul_f32:
    push rbx
    push r12
    push r13
    push r14
    mov rbx, rdi                        ; g
    mov r12, rsi                        ; u
    mov r13, rdx                        ; out
    mov r14, rcx                        ; n
    xor eax, eax
.lp:
    cmp rax, r14
    jae .done
    movss xmm0, [rbx+rax*4]             ; g
    call f32_sigmoid                    ; xmm0 = sigmoid(g)
    vmulss xmm0, xmm0, [rbx+rax*4]       ; * g  -> silu(g)
    vmulss xmm0, xmm0, [r12+rax*4]       ; * u
    movss [r13+rax*4], xmm0
    inc rax
    jmp .lp
.done:
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; vec_add_f32(rdi=dst, rsi=src, rdx=n)  dst[i] += src[i], 4-wide
; ---------------------------------------------------------------------------
vec_add_f32:
    push rbx
    mov rbx, rdx
    xor eax, eax
.lp:
    cmp rax, rbx
    jae .done
    movups xmm0, [rdi+rax*4]
    vaddps xmm0, xmm0, [rsi+rax*4]
    movups [rdi+rax*4], xmm0
    add rax, 4
    jmp .lp
.done:
    pop rbx
    ret

; ---------------------------------------------------------------------------
; gemv_f32(rdi=W, rsi=K, rdx=M, rcx=x, r8=y)
;   y[j] = sum_k W[j*K + k] * x[k]      (W row-major M x K, f32)
; ---------------------------------------------------------------------------
gemv_f32:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                        ; W
    mov rbp, rsi                        ; K
    mov r12, rdx                        ; M
    mov r13, rcx                        ; x
    mov r14, r8                         ; y
    xor r15d, r15d                      ; j
.row:
    cmp r15d, r12d
    jae .done
    ; dot = sum W[j*K..] * x[0..K)
    mov rax, r15
    imul rax, rbp
    lea rdi, [rbx+rax*4]                ; row ptr
    vxorps xmm0, xmm0, xmm0             ; acc
    xor eax, eax                        ; k (reuse rax? no - rax held row; recompute below)
    ; use rcx as k counter? rcx held x - moved to r13 already. use r10
    xor r10d, r10d
.k:
    cmp r10, rbp
    jae .kdone
    movss xmm1, [rdi+r10*4]
    vmulss xmm1, xmm1, [r13+r10*4]
    vaddss xmm0, xmm0, xmm1
    inc r10
    jmp .k
.kdone:
    movss [r14+r15*4], xmm0
    inc r15d
    jmp .row
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; conv3_f32(rdi=bx, rsi=st, rdx=w, rcx=out, r8=ne)
;   st: 2*ne f32 = [older(t-2) row, newer(t-1) row]
;   w : ne*3 f32, w[c*3+k] weight for tap k (k=0 oldest .. k=2 newest)
;   out[c] = st0[c]*w[c*3+0] + st1[c]*w[c*3+1] + bx[c]*w[c*3+2]
;   then st <- [st1, bx]  (memmove + copy)
; ---------------------------------------------------------------------------
conv3_f32:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                        ; bx
    mov rbp, rsi                        ; st
    mov r12, rdx                        ; w
    mov r13, rcx                        ; out
    mov r14, r8                         ; ne
    lea r10, [rbp+r14*4]                ; st1 base
    xor r15d, r15d                      ; c
.c:
    cmp r15d, r14d
    jae .shift
    ; out[c] = st0*w0 + st1*w1 + bx*w2
    mov rax, r15
    lea rcx, [rax+rax*2]                ; c*3
    movss xmm0, [rbp+rax*4]             ; st0[c]
    vmulss xmm0, xmm0, [r12+rcx*4]       ; *w0
    movss xmm1, [r10+rax*4]             ; st1[c]
    vmulss xmm1, xmm1, [r12+rcx*4+4]     ; *w1
    vaddss xmm0, xmm0, xmm1
    movss xmm1, [rbx+rax*4]             ; bx[c]
    vmulss xmm1, xmm1, [r12+rcx*4+8]     ; *w2
    vaddss xmm0, xmm0, xmm1
    movss [r13+rax*4], xmm0
    inc r15d
    jmp .c
.shift:
    ; st[0..ne) = st[ne..2ne) ; st[ne..2ne) = bx
    ; copy backwards-safe: regions disjoint (st0<-st1 same buffer offset ne)
    ; use rep movsq? st1 -> st0 overlaps? src=[rbp+ne*4], dst=[rbp], len=ne*4
    ; forward copy is safe (dst < src, no overlap issue since copying upward)
    xor eax, eax
.sc:
    cmp rax, r14
    jae .bxcp
    movss xmm0, [r10+rax*4]
    movss [rbp+rax*4], xmm0
    inc rax
    jmp .sc
.bxcp:
    xor eax, eax
.bc:
    cmp rax, r14
    jae .done
    movss xmm0, [rbx+rax*4]
    movss [r10+rax*4], xmm0
    inc rax
    jmp .bc
.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret
