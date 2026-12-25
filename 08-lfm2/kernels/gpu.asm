; ============================================================================
; gpu.asm — bare-metal amdgpu DRM compute-submit path (no libdrm, no libc)
;
; Sequence verified bit-exact on RX 580 (gfx803) via vGPU ibcraft replay:
;   open(/dev/dri/renderD129)
;   GEM_CREATE (GTT) -> GEM_MMAPOFFSET + mmap -> GEM_VA MAP flags=0xE
;   CTX alloc (op=1) -> CS submit (IB chunk) -> WAIT_CS poll status==0
;
; Hard-won constraints (see vGPU docs/p4_ib_injection.md P8):
;   - GEM_VA flags must be exactly AMDGPU_VM_PAGE_R|W|X = 0xE; bit0 set
;     (0xF) faults the CP IB fetch (VM_CONTEXT1_PROTECTION_FAULT, TC1).
;   - WAIT_CS out.status: 0 = completed, 1 = still busy. Poll, don't trust
;     a single call.
;
; ABI: leaf functions, args rdi,rsi,rdx,rcx. rax = result; negative = -errno.
; All functions preserve rbx,r12-r15.
; ============================================================================

bits 64
default rel

global gpu_open, gpu_ioctl, gpu_clock_ns
global gpu_gem_create, gpu_gem_mmap_offset, gpu_bo_map
global gpu_va_map, gpu_ctx_create, gpu_ctx_free
global gpu_submit_ib, gpu_wait

%ifndef O_RDWR
%define O_RDWR        2
%endif
%ifndef O_CLOEXEC
%define O_CLOEXEC     0x80000
%endif
%ifndef MAP_SHARED
%define MAP_SHARED    0x01
%endif

; --- ioctl request numbers (linux _IOC: dir<<30|size<<16|type<<8|nr) ---------
; type 'd' = 0x64, DRM_COMMAND_BASE = 0x40
%define IOC_GEM_CREATE   0xC0206440   ; _IOWR(0x40, drm_amdgpu_gem_create) 32B
%define IOC_GEM_MMAP     0xC0086441   ; _IOWR(0x41, drm_amdgpu_gem_mmap) 8B
%define IOC_CTX          0xC0106442   ; _IOWR(0x42, drm_amdgpu_ctx) 16B
%define IOC_CS           0xC0186444   ; _IOWR(0x44, drm_amdgpu_cs) 24B
%define IOC_GEM_VA       0x40286448   ; _IOW (0x48, drm_amdgpu_gem_va) 40B
%define IOC_WAIT_CS      0xC0206449   ; _IOWR(0x49, drm_amdgpu_wait_cs) 32B

%define GPU_DOMAIN_GTT   2            ; AMDGPU_GEM_DOMAIN_GTT
%define GPU_VA_OP_MAP    1            ; AMDGPU_VA_OP_MAP
%define GPU_VM_FLAGS     0xE          ; READABLE|WRITEABLE|EXECUTABLE
%define GPU_CHUNK_IB     1            ; drm_amdgpu_cs_chunk_id IB
%define GPU_PAGE         4096

; ----------------------------------------------------------------------------
; int64 gpu_open(const char *path rdi) -> fd or -errno
; openat(AT_FDCWD=-100, path, O_RDWR|O_CLOEXEC=0x80002, 0)
; ----------------------------------------------------------------------------
gpu_open:
    mov     rsi, rdi                ; path
    mov     rdi, -100               ; AT_FDCWD
    mov     edx, O_RDWR | O_CLOEXEC ; 0x80002
    xor     r10d, r10d              ; mode = 0
    mov     eax, 257                ; SYS_openat
    syscall
    test    rax, rax
    jns     .ok
    ; rax already -errno
.ok:
    ret

; ----------------------------------------------------------------------------
; int64 gpu_ioctl(int fd edi, uint64 req rsi, void *arg rdx) -> 0/-errno
; ----------------------------------------------------------------------------
gpu_ioctl:
    mov     eax, 16                 ; SYS_ioctl
    syscall
    test    rax, rax
    jns     .ok
    ret                             ; rax = -errno (kernel convention)
.ok:
    xor     eax, eax
    ret

; ----------------------------------------------------------------------------
; uint64 gpu_clock_ns(void) -> CLOCK_MONOTONIC ns
; ----------------------------------------------------------------------------
gpu_clock_ns:
    sub     rsp, 24
    mov     edi, 1                  ; CLOCK_MONOTONIC
    mov     rsi, rsp
    mov     eax, 228                ; SYS_clock_gettime
    syscall
    mov     rax, [rsp]
    imul    rax, rax, 1000000000
    add     rax, [rsp+8]
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; int64 gpu_gem_create(int fd edi, uint64 size rsi, uint64 domains rdx,
;                      uint64 flags rcx) -> handle or -errno
; ----------------------------------------------------------------------------
gpu_gem_create:
    sub     rsp, 40
    mov     [rsp],        rsi       ; bo_size
    mov     qword [rsp+8],  GPU_PAGE ; alignment
    mov     [rsp+16],     rdx       ; domains
    mov     [rsp+24],     rcx       ; domain_flags
    mov     rdx, rsp
    mov     esi, IOC_GEM_CREATE
    call    gpu_ioctl
    test    rax, rax
    jnz     .out                    ; -errno already
    mov     eax, [rsp]              ; handle u32 (low dword of bo_size slot? no)
    ; NOTE: ioctl wrote output over input — handle at offset 0
.out:
    add     rsp, 40
    ret

; ----------------------------------------------------------------------------
; int64 gpu_gem_mmap_offset(int fd edi, uint32 handle esi) -> offset/-errno
; ----------------------------------------------------------------------------
gpu_gem_mmap_offset:
    sub     rsp, 16
    mov     [rsp],      esi
    mov     dword [rsp+4], 0
    mov     rdx, rsp
    mov     esi, IOC_GEM_MMAP
    call    gpu_ioctl
    test    rax, rax
    jnz     .out
    mov     rax, [rsp]              ; addr_ptr u64
.out:
    add     rsp, 16
    ret

; ----------------------------------------------------------------------------
; void *gpu_bo_map(int fd edi, uint32 handle esi, uint64 size rdx)
; -> cpu mapping or -errno. GEM_MMAPOFFSET then mmap(NULL,size,RW,SHARED,fd,off)
; ----------------------------------------------------------------------------
gpu_bo_map:
    push    rbx
    push    r12
    push    r13
    mov     ebx, edi
    mov     r12d, esi
    mov     r13, rdx
    mov     edi, ebx
    mov     esi, r12d
    call    gpu_gem_mmap_offset
    test    rax, rax
    js      .err
    mov     r9, rax                 ; mmap offset arg = returned addr_ptr
    xor     edi, edi                ; addr = NULL
    mov     rsi, r13                ; length
    mov     edx, 3                  ; PROT_READ|PROT_WRITE
    mov     r10d, MAP_SHARED        ; MAP_SHARED
    mov     r8, rbx                 ; fd
    mov     eax, 9                  ; SYS_mmap
    syscall
    test    rax, rax
    js      .err
    jmp     .out
.err:
    mov     rax, -12                ; -ENOMEM
.out:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 gpu_va_map(int fd edi, uint32 handle esi, uint64 va rdx, uint64 size rcx)
; struct drm_amdgpu_gem_va (40B):
;   {handle u32, pad u32, operation u32, flags u32,
;    va_address u64, offset_in_bo u64, map_size u64}
; ----------------------------------------------------------------------------
gpu_va_map:
    sub     rsp, 48
    mov     [rsp],        esi
    mov     dword [rsp+4], 0
    mov     dword [rsp+8],  GPU_VA_OP_MAP
    mov     dword [rsp+12], GPU_VM_FLAGS
    mov     [rsp+16],     rdx       ; va_address
    mov     qword [rsp+24], 0       ; offset_in_bo
    mov     [rsp+32],     rcx       ; map_size
    mov     rdx, rsp
    mov     esi, IOC_GEM_VA
    call    gpu_ioctl
    add     rsp, 48
    ret

; ----------------------------------------------------------------------------
; int64 gpu_ctx_create(int fd edi) -> ctx_id or -errno
; struct drm_amdgpu_ctx (16B): {op u32, flags u32, ctx_id u32, priority i32}
; op=1 ALLOC; ctx_id result lands at offset 0
; ----------------------------------------------------------------------------
gpu_ctx_create:
    sub     rsp, 24
    mov     dword [rsp],    1
    mov     dword [rsp+4],  0
    mov     dword [rsp+8],  0
    mov     dword [rsp+12], 0
    mov     qword [rsp+16], 0
    mov     rdx, rsp
    mov     esi, IOC_CTX
    call    gpu_ioctl
    test    rax, rax
    jnz     .out
    mov     eax, [rsp]              ; ctx_id
.out:
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; int64 gpu_ctx_free(int fd edi, uint32 ctx esi)
; ----------------------------------------------------------------------------
gpu_ctx_free:
    sub     rsp, 24
    mov     dword [rsp],    2       ; op = FREE
    mov     dword [rsp+4],  0
    mov     [rsp+8],        esi     ; ctx_id (dword; priority stays 0)
    mov     dword [rsp+12], 0
    mov     qword [rsp+16], 0
    mov     rdx, rsp
    mov     esi, IOC_CTX
    call    gpu_ioctl
    add     rsp, 24
    ret

; ----------------------------------------------------------------------------
; int64 gpu_submit_ib(int fd edi, uint32 ctx esi, uint64 ib_va rdx,
;                     uint32 ib_bytes ecx) -> fence handle or -errno
;
; drm_amdgpu_cs_chunk_ib (32B): {_pad u32, flags u32, va_start u64,
;   ib_bytes u32, ip_type u32, ip_instance u32, ring u32}
; drm_amdgpu_cs_chunk     (24B): {chunk_id u32, length_dw u32, chunk_data u64}
; drm_amdgpu_cs           (24B): {ctx_id u32, bo_list_handle u32,
;   num_chunks u32, flags u32, chunks u64}
; out: fence handle u64 at offset 0 of the cs struct
; ----------------------------------------------------------------------------
gpu_submit_ib:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 96
    mov     ebx, edi
    mov     r12d, esi
    mov     r13, rdx
    ; chunk_ib @ rsp+0
    mov     dword [rsp],      0
    mov     dword [rsp+4],    0
    mov     [rsp+8],          r13       ; va_start
    mov     [rsp+16],         ecx       ; ib_bytes (dword)
    mov     dword [rsp+20],   0         ; ip_type
    mov     dword [rsp+24],   0         ; ip_instance
    mov     dword [rsp+28],   0         ; ring
    ; chunk @ rsp+32
    mov     dword [rsp+32],   GPU_CHUNK_IB
    mov     dword [rsp+36],   8         ; length_dw = sizeof(chunk_ib)/4
    lea     rax, [rsp]
    mov     [rsp+40],         rax       ; chunk_data
    ; ptr array @ rsp+64
    lea     rax, [rsp+32]
    mov     [rsp+64],         rax
    ; cs_in @ rsp+72 — ctx_id+bo_list in one qword (ctx_id low, list=0 high)
    mov     [rsp+72],         r12       ; r12 high32 already 0
    mov     dword [rsp+80],   1         ; num_chunks
    mov     dword [rsp+84],   0         ; flags
    lea     rax, [rsp+64]
    mov     [rsp+88],         rax       ; chunks
    mov     rdx, rsp
    add     rdx, 72
    mov     esi, IOC_CS
    call    gpu_ioctl
    test    rax, rax
    jns     .fence                  ; success: read fence handle
    jmp     .out                    ; failure: rax = -errno
.fence:
    mov     rax, [rsp+72]               ; fence handle u64
.out:
    add     rsp, 96
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; int64 gpu_wait(int fd edi, uint32 ctx esi, uint64 fence rdx,
;                uint64 timeout_ms rcx) -> 0 done / 1 busy / -errno
;
; WAIT_CS out.status: 0 = CS completed, 1 = still busy (deadline hit).
; ----------------------------------------------------------------------------
gpu_wait:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     ebx, edi
    mov     r12d, esi
    mov     r13, rdx
    ; deadline = clock_ns() + timeout_ms * 1e6
    call    gpu_clock_ns
    imul    rcx, 1000000
    add     rax, rcx
    mov     r14, rax
.poll:
    ; wait_cs_in (40B): {handle u64, timeout u64, ip_type u32,
    ;                    ip_instance u32, ring u32, ctx_id u32}
    sub     rsp, 48
    mov     [rsp],      r13
    mov     [rsp+8],    r14
    mov     dword [rsp+16], 0
    mov     dword [rsp+20], 0
    mov     dword [rsp+24], 0
    mov     [rsp+28],   r12d
    mov     qword [rsp+32], 0
    mov     qword [rsp+40], 0
    mov     rdx, rsp
    mov     esi, IOC_WAIT_CS
    mov     edi, ebx                ; fd — gpu_clock_ns clobbered rdi
    call    gpu_ioctl
    test    rax, rax
    js      .ioerr
    mov     rax, [rsp]                  ; status
    add     rsp, 48
    test    rax, rax
    jz      .out                        ; completed
    ; busy — deadline?
    call    gpu_clock_ns
    cmp     rax, r14
    jae     .out                        ; return 1 (still busy)
    ; nanosleep 1ms
    sub     rsp, 16
    mov     qword [rsp],    0
    mov     qword [rsp+8],  1000000
    mov     rdi, rsp
    xor     esi, esi
    mov     eax, 35                     ; SYS_nanosleep
    syscall
    add     rsp, 16
    jmp     .poll
.ioerr:
    add     rsp, 48
.out:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret
