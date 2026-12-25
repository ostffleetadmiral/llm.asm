; ============================================================================
; test_ops.asm — unit tests for kernels/ops.asm against NumPy-generated data.
;   ./test_ops
; Prints "name err" per section; exit 0 if all errs < 1e-3.
; ============================================================================

bits 64
default rel

%ifndef AVX1
%define AVX1 0
%endif
%include "constants.inc"
%include "isa.inc"

extern sys_write_all, sys_exit_group
extern write_cstr, write_u64
extern f32_exp, f32_log, sincos_f64, f32_sigmoid
extern rmsnorm_f32, rope_heads_f32, softmax_f32
extern silu_mul_f32, vec_add_f32, gemv_f32, conv3_f32

global _start

section .rodata
%include "test_ops_data.inc"
msg_pass: db 'PASS',10,0
msg_bad:  db 'FAIL',10,0
msg_exp:  db 'exp',0
msg_log:  db 'log',0
msg_sin:  db 'sincos',0
msg_sig:  db 'sigmoid',0
msg_rms:  db 'rmsnorm',0
msg_rope: db 'rope',0
msg_sm:   db 'softmax',0
msg_smu:  db 'silu_mul',0
msg_gv:   db 'gemv',0
msg_cv:   db 'conv3',0
msg_sp:   db ' err=',0
nl:       db 10,0
test_rc_one: dd 1.0
align 16
test_rc_abs: dd 0x7fffffff,0,0x7fffffff,0
test_rc_eps: dd 0x3727c5ac             ; 1e-5? computed below -> use meta
align 16
test_rc_den: dd 0x3a83126f             ; 0.001
test_rc_million: dd 1000000.0
test_rc_tol: dd 0x3a83126f             ; 0.001

section .bss
y_buf:    resb 8192
st_buf:   resb 8192
max_err:  resd 1
fail_flag: resd 1

section .text
_start:
    ; ---------- f32_exp: 8 cases (x, exp) pairs ----------
    xor ebx, ebx
.exp_lp:
    cmp ebx, 8
    jae .exp_dn
    vmovss xmm0, [t_exp+rbx*8]
    call f32_exp
    lea rdi, [t_exp+rbx*8+4]
    call chk_f32
    inc ebx
    jmp .exp_lp
.exp_dn:
    lea rsi, [msg_exp]
    call report
    ; ---------- f32_log: 6 cases ----------
    xor ebx, ebx
.log_lp:
    cmp ebx, 6
    jae .log_dn
    vmovss xmm0, [t_log+rbx*8]
    call f32_log
    lea rdi, [t_log+rbx*8+4]
    call chk_f32
    inc ebx
    jmp .log_lp
.log_dn:
    lea rsi, [msg_log]
    call report
    ; ---------- sincos_f64: 8 cases ----------
    xor ebx, ebx
.sin_lp:
    cmp ebx, 8
    jae .sin_dn
    vmovsd xmm0, [t_sin_ang+rbx*8]
    call sincos_f64                       ; xmm0=cos, xmm1=sin
    vmovaps xmm8, xmm1                   ; save sin (chk_f32 clobbers xmm1)
    ; chk cos
    lea rdi, [t_sin_res+rbx*8]
    call chk_f32
    ; chk sin
    vmovss xmm0, xmm8
    lea rdi, [t_sin_res+rbx*8+4]
    call chk_f32
    inc ebx
    jmp .sin_lp
.sin_dn:
    lea rsi, [msg_sin]
    call report
    ; ---------- f32_sigmoid: 5 cases ----------
    xor ebx, ebx
.sig_lp:
    cmp ebx, 5
    jae .sig_dn
    vmovss xmm0, [t_sig+rbx*8]
    call f32_sigmoid
    lea rdi, [t_sig+rbx*8+4]
    call chk_f32
    inc ebx
    jmp .sig_lp
.sig_dn:
    lea rsi, [msg_sig]
    call report
    ; ---------- rmsnorm: n=8 ----------
    movups xmm0, [t_rms_x]
    movups [rel y_buf], xmm0
    movups xmm0, [t_rms_x+16]
    movups [rel y_buf+16], xmm0
    lea rdi, [rel y_buf]
    lea rsi, [t_rms_w]
    mov rdx, 8
    lea rcx, [rel y_buf+64]
    vmovss xmm0, [t_rms_eps]
    call rmsnorm_f32
    xor ebx, ebx
.rms_lp:
    cmp ebx, 8
    jae .rms_dn
    vmovss xmm0, [rel y_buf+64+rbx*4]
    lea rdi, [t_rms_y+rbx*4]
    call chk_f32
    inc ebx
    jmp .rms_lp
.rms_dn:
    lea rsi, [msg_rms]
    call report
    ; ---------- rope: n_heads=2, head_dim=8, n_rot=4 ----------
    movups xmm0, [t_rope_x]
    movups [rel y_buf], xmm0
    movups xmm0, [t_rope_x+16]
    movups [rel y_buf+16], xmm0
    movups xmm0, [t_rope_x+32]
    movups [rel y_buf+32], xmm0
    movups xmm0, [t_rope_x+48]
    movups [rel y_buf+48], xmm0
    lea rdi, [rel y_buf]
    mov esi, 2
    mov edx, 8
    mov ecx, 4
    lea r8,  [t_rope_cos]
    lea r9,  [t_rope_sin]
    call rope_heads_f32
    xor ebx, ebx
.rope_lp:
    cmp ebx, 16
    jae .rope_dn
    vmovss xmm0, [rel y_buf+rbx*4]
    lea rdi, [t_rope_y+rbx*4]
    call chk_f32
    inc ebx
    jmp .rope_lp
.rope_dn:
    lea rsi, [msg_rope]
    call report
    ; ---------- softmax: n=8 ----------
    movups xmm0, [t_sm_x]
    movups [rel y_buf], xmm0
    movups xmm0, [t_sm_x+16]
    movups [rel y_buf+16], xmm0
    lea rdi, [rel y_buf]
    mov esi, 8
    call softmax_f32
    xor ebx, ebx
.sm_lp:
    cmp ebx, 8
    jae .sm_dn
    vmovss xmm0, [rel y_buf+rbx*4]
    lea rdi, [t_sm_y+rbx*4]
    call chk_f32
    inc ebx
    jmp .sm_lp
.sm_dn:
    lea rsi, [msg_sm]
    call report
    ; ---------- silu_mul: n=8 ----------
    lea rdi, [t_sm2_g]
    lea rsi, [t_sm2_u]
    lea rdx, [rel y_buf]
    mov ecx, 8
    call silu_mul_f32
    xor ebx, ebx
.smu_lp:
    cmp ebx, 8
    jae .smu_dn
    vmovss xmm0, [rel y_buf+rbx*4]
    lea rdi, [t_sm2_y+rbx*4]
    call chk_f32
    inc ebx
    jmp .smu_lp
.smu_dn:
    lea rsi, [msg_smu]
    call report
    ; ---------- gemv_f32: K=8 M=3 ----------
    lea rdi, [t_gv_W]
    mov esi, 8
    mov edx, 3
    lea rcx, [t_gv_x]
    lea r8,  [rel y_buf]
    call gemv_f32
    xor ebx, ebx
.gv_lp:
    cmp ebx, 3
    jae .gv_dn
    vmovss xmm0, [rel y_buf+rbx*4]
    lea rdi, [t_gv_y+rbx*4]
    call chk_f32
    inc ebx
    jmp .gv_lp
.gv_dn:
    lea rsi, [msg_gv]
    call report
    ; ---------- conv3: ne=4 ----------
    ; copy st (8 floats) to st_buf
    movups xmm0, [t_cv_st]
    movups [rel st_buf], xmm0
    movups xmm0, [t_cv_st+16]
    movups [rel st_buf+16], xmm0
    lea rdi, [t_cv_bx]
    lea rsi, [rel st_buf]
    lea rdx, [t_cv_w]
    lea rcx, [rel y_buf]
    mov r8d, 4
    call conv3_f32
    xor ebx, ebx
.cv_lp:
    cmp ebx, 4
    jae .cv_dn
    vmovss xmm0, [rel y_buf+rbx*4]
    ; expected: st0*w0+st1*w1+bx*w2 -> t_cv_y
    lea rdi, [t_cv_y+rbx*4]
    call chk_f32
    inc ebx
    jmp .cv_lp
.cv_dn:
    ; verify state shift: st_buf[0..4) == old st[1] row, st_buf[4..8) == bx
    ; old st row1 = t_cv_st+16, bx = t_cv_bx
    xor ebx, ebx
.cvs_lp:
    cmp ebx, 4
    jae .cvs_dn
    vmovss xmm0, [rel st_buf+rbx*4]
    lea rdi, [t_cv_st+16+rbx*4]
    call chk_f32
    inc ebx
    jmp .cvs_lp
.cvs_dn:
    xor ebx, ebx
.cvb_lp:
    cmp ebx, 4
    jae .final
    vmovss xmm0, [rel st_buf+16+rbx*4]
    lea rdi, [t_cv_bx+rbx*4]
    call chk_f32
    inc ebx
    jmp .cvb_lp
.final:
    lea rsi, [msg_cv]
    call report
    mov eax, [rel fail_flag]
    mov edi, eax
    call sys_exit_group

; ---------------------------------------------------------------------------
; chk_f32: xmm0 = got, rdi = expected f32 ptr -> update max_err (rel err)
; ---------------------------------------------------------------------------
chk_f32:
    push rbx
    vmovss xmm1, [rdi]
    vsubss xmm2, xmm0, xmm1
    vandps xmm2, xmm2, [test_rc_abs]
    vandps xmm1, xmm1, [test_rc_abs]
    vaddss xmm1, xmm1, [test_rc_den]    ; |exp| + 0.001
    vdivss xmm2, xmm2, xmm1             ; rel-ish err
    vmovss xmm3, [rel max_err]
    maxss xmm3, xmm2
    movss [rel max_err], xmm3
    pop rbx
    ret

; ---------------------------------------------------------------------------
; report: rsi = name cstr -> print "name err=<max_err>\n", reset max_err
; ---------------------------------------------------------------------------
report:
    push rbx
    push r12
    push r13
    mov rbx, rsi
    mov rsi, rbx
    mov edi, 1
    call write_cstr
    mov edi, 1
    lea rsi, [msg_sp]
    call write_cstr
    ; print err*1e6 as u64 (ppm-ish); flag fail if > 1000 (err > 1e-3)
    vmovss xmm0, [rel max_err]
    vmulss xmm0, xmm0, [test_rc_million]
    vcvtss2si rax, xmm0
    mov rsi, rax
    mov edi, 1
    call write_u64
    mov edi, 1
    lea rsi, [nl]
    call write_cstr
    ; fail flag
    vmovss xmm0, [rel max_err]
    vmovss xmm1, [test_rc_tol]
    vcomiss xmm0, xmm1
    jbe .ok
    mov dword [rel fail_flag], 1
.ok:
    pxor xmm0, xmm0
    movss [rel max_err], xmm0
    pop r13
    pop r12
    pop rbx
    ret
