; ============================================================================
; pool.asm — MoE expert thread pool for 08-lfm2 (zero-libc clone+futex)
;
; Static task assignment: TOP_K=4 expert tasks are dealt round-robin to
; pw_n threads (thread tid handles tasks tid, tid+pw_n, ...). Exactly 4
; equal-cost tasks -> pw_n capped at 4 (pool_init clamps).
;
; Synchronization (no shared claim counter -> no stolen-slot races):
;   - job fields job_il/job_chosen/job_par written, then pw_gen bumped
;     (lock inc = release; x86 TSO gives acquire on the reader side)
;   - each worker runs its assigned tasks, then stores the gen it completed
;     into its private 64B done slot (done_arr[tid*64])
;   - main does its own tasks, then spins until every worker slot == job gen
;   - partbuf is 4-deep ring indexed by job_par = gen & 3, so a worker still
;     finishing an older job writes a different buffer than the current one
;
;   pool_init(rdi=n_total) -> rax actual threads (0 = auto, clamp [1,4])
;   pool_dispatch() -> rax = job_par ; blocks until all tasks complete
;
; extern expert_run(rdi=tid, esi=task, edx=par) — model.asm
; ============================================================================

bits 64
default rel

%ifndef AVX1
%define AVX1 0
%endif
%include "constants.inc"
%include "isa.inc"

extern sys_mmap_anon, sys_detect_cpus
extern expert_run

global pool_init, pool_dispatch
global job_il, job_chosen, partbuf, ws_area

%define POOL_MAX_THREADS   4            ; 4 equal tasks -> >4 threads idle
%define POOL_TOPK          4
%define WS_GV              0
%define WS_UV              6144            ; 1536 f32
%define WS_GUV             12288           ; 1536 f32
%define WS_QG              18432           ; quantize_q8 buf for K=1536
%define WS_SIZE            20736
%define POOL_SPIN           200000
%define PARTBUF_SZ          (4*2048*4)

section .bss
pw_n:       resq 1
pw_gen:     resd 1
pw_stop:    resd 1
pw_waiters: resd 1
done_arr:   resb POOL_MAX_THREADS*64
job_il:     resd 1
job_chosen: resd 4
job_par:    resd 1
partbuf:    resb 4*PARTBUF_SZ            ; 4-deep ring by gen&3
ws_area:    resb WS_SIZE*POOL_MAX_THREADS

section .text

; ---------------------------------------------------------------------------
; uint64 pool_init(uint64 n_total)  0 = auto -> min(avail,4)
; ---------------------------------------------------------------------------
pool_init:
    push rbx
    push r12
    push r13
    mov r12, rdi
    test r12, r12
    jnz .req
    call sys_detect_cpus
    mov r12, rax
.req:
    cmp r12, 1
    jge .ok
    mov r12, 1
.ok:
    cmp r12, POOL_MAX_THREADS
    jle .store
    mov r12, POOL_MAX_THREADS
.store:
    mov [pw_n], r12
    mov dword [pw_gen], 0
    mov dword [pw_stop], 0
    mov dword [pw_waiters], 0
    cmp r12, 1
    jle .out
    mov ebx, 1                           ; worker tid
.spawn:
    cmp rbx, r12
    jae .out
    mov rdi, WORKER_STACK_SIZE
    call sys_mmap_anon
    test rax, rax
    js .spawn_fail
    lea rsi, [rax + WORKER_STACK_SIZE - 16]
    mov [rsi], rbx
    mov edi, CLONE_THREAD_FLAGS
    xor edx, edx
    xor r10d, r10d
    xor r8d, r8d
    mov eax, SYS_clone
    syscall
    test rax, rax
    jz .worker_entry
    js .spawn_fail
    inc rbx
    jmp .spawn
.spawn_fail:
    lea rax, [rbx-1]
    mov [pw_n], rax
.out:
    mov rax, [pw_n]
    pop r13
    pop r12
    pop rbx
    ret

; ---------------------------------------------------------------------------
; worker entry (child stack: [rsp] = tid)
; ---------------------------------------------------------------------------
.worker_entry:
    pop r12                             ; tid
    and rsp, -16
    xor r13d, r13d                      ; my_gen = 0
.wait:
    mov ecx, POOL_SPIN
.spin:
    mov eax, [pw_gen]
    cmp eax, r13d
    jne .got
    pause
    dec ecx
    jnz .spin
    lock inc dword [pw_waiters]
    mov eax, [pw_gen]
    cmp eax, r13d
    jne .unwait
    lea rdi, [pw_gen]
    mov esi, FUTEX_WAIT_PRIVATE
    mov edx, r13d
    xor r10d, r10d
    xor r8d, r8d
    xor r9d, r9d
    mov eax, SYS_futex
    syscall
.unwait:
    lock dec dword [pw_waiters]
    jmp .wait
.got:
    cmp dword [pw_stop], 0
    jne .exit
    mov r13d, eax                       ; latch gen
    mov r15d, [job_par]                 ; par for this job (stable per gen)
    ; assigned tasks: t = tid, tid+pw_n, ... < TOPK
    mov ebx, r12d                       ; task = tid
.task:
    cmp ebx, POOL_TOPK
    jae .sig
    mov edi, r12d
    mov esi, ebx
    mov edx, r15d
    call expert_run
    mov eax, [pw_n]
    add ebx, eax                        ; task += stride
    jmp .task
.sig:
    ; store completed gen to private slot (plain store; x86 TSO)
    mov eax, r13d
    mov rcx, r12
    shl rcx, 6
    mov [done_arr+rcx], eax
    jmp .wait
.exit:
    xor edi, edi
    mov eax, SYS_exit
    syscall
    hlt

; ---------------------------------------------------------------------------
; pool_dispatch() -> rax = job_par ; publishes job, main works, waits workers
; ---------------------------------------------------------------------------
pool_dispatch:
    push rbx
    push r12
    push r13
    ; publish par + bump gen (release via lock inc)
    mov eax, [pw_gen]
    and eax, 3
    mov [job_par], eax
    lock inc dword [pw_gen]
    mov r13d, [pw_gen]                  ; this job's gen
    lea rdi, [pw_gen]
    mov esi, FUTEX_WAKE_PRIVATE
    mov edx, FUTEX_WAKE_ALL
    xor r10d, r10d
    xor r8d, r8d
    xor r9d, r9d
    mov eax, SYS_futex
    syscall
    ; main's tasks: t = 0, pw_n, ...
    xor r12d, r12d                      ; task = 0
    mov rbx, [pw_n]                     ; stride
.mtask:
    cmp r12d, POOL_TOPK
    jae .waitw
    mov edi, 0
    mov esi, r12d
    mov edx, [job_par]
    call expert_run
    add r12d, ebx
    jmp .mtask
.waitw:
    ; wait until every worker slot == r13d (sequential; slots move fwd only)
    mov ecx, [pw_n]
    cmp ecx, 1
    jle .out
    mov r12d, 1                         ; tid = 1 .. pw_n-1
.wt:
    cmp r12d, ecx
    jae .out
    mov eax, r12d
    shl rax, 6
    cmp dword [done_arr+rax], r13d
    je .wn
    pause
    jmp .wt
.wn:
    inc r12d
    jmp .wt
.out:
    mov eax, [job_par]
    pop r13
    pop r12
    pop rbx
    ret
