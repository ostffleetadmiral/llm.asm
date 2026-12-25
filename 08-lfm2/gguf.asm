; ============================================================================
; gguf.asm — name-indexed GGUF v2/v3 reader for lfm2 (Linux, zero libc)
;
; Adapted from 00-engine/runtime/cli/gguf.inc, extended to keep tensor and
; metadata names so the model layer can resolve blk.N.* tensors by name.
;
; Tensor record (64 bytes, g_records):
;   +0   name_ptr   dq   -> bytes inside the mmap'd file
;   +8   name_len   dd   (low) | ndims dd (high)
;   +16  ggml_type  dd
;   +20  pad        dd
;   +24  offset     dq   -> relative to tensor data section
;   +32  nbytes     dq   -> on-disk size (-1 = unsupported quant)
;   +40  dims       dq 4  -> ne[0..ne[3]]; missing dims stored as 1
;   (record stride 72)  -> ne[0..ne[3]]; missing dims stored as 1
;
; Meta record (48 bytes, g_meta):
;   +0   key_ptr    dq
;   +8   key_len    dd
;   +12  pad        dd
;   +16  val_ptr    dq   -> scalar: raw value bytes; array: first element
;   +24  val_type   dd   -> element type (arrays) or value type (scalars)
;   +28  elem_type  dd
;   +32  count      dq   -> array element count; scalars: 1
;
; API:
;   gguf_load(path)      -> rax = 0 ok, -1 error
;   gguf_find(name,len)  -> rax = tensor record ptr or 0
;   gguf_meta(key,len)   -> rax = meta record ptr or 0
;   gguf_tensor(rec)     -> rax = host pointer to tensor bytes
; ============================================================================

bits 64
default rel

%ifndef SSE2
%define SSE2 0
%endif
%if SSE2
%include "sse2_compat.inc"
%endif
%include "constants.inc"

global gguf_load, gguf_free, gguf_find, gguf_meta, gguf_tensor

extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_munmap
extern sys_write_all
extern str_len
extern str_eq
extern write_cstr
extern write_u64

%define GGUF_MAX_TENSORS   1024
%define GGUF_MAX_META      256
%define GGUF_MAX_NDIMS      4

section .rodata
; ggml_type -> (elements per block, bytes per block); 0 = no block codec
quant: dw 1,4, 1,2, 32,18, 32,20, 0,0, 0,0, 32,22, 32,24, 32,34, 32,36
       dw 256,84, 256,110, 256,144, 256,176, 256,210, 256,292
       dw 256,66, 256,74, 256,98, 256,50, 32,18, 256,110, 256,82, 256,136
       dw 1,1, 1,2, 1,4, 1,8, 1,8, 256,56, 1,2, 0,0, 0,0, 0,0
       dw 256,54, 256,66, 0,0, 0,0, 0,0, 32,17, 64,36, 128,18, 64,18
quant_count equ ($-quant)/4

; GGUF value types
%define VT_U8   0
%define VT_I8   1
%define VT_U16  2
%define VT_I16  3
%define VT_U32  4
%define VT_I32  5
%define VT_F32  6
%define VT_BOOL 7
%define VT_STR  8
%define VT_ARR  9
%define VT_U64  10
%define VT_I64  11
%define VT_F64  12

value_width: db 1,1,2,2,4,4,4,1,0,0,8,8,8

section .data
big_endian: db 0

section .bss
g_base:      resq 1                  ; mmap base of whole file
g_size:      resq 1                  ; file size
g_end:       resq 1                  ; base + size
g_data_off:  resq 1                  ; absolute offset of tensor payload
g_ntensors:  resq 1
g_nmeta:     resq 1
g_alignment: resq 1
g_records:   resb GGUF_MAX_TENSORS * 72
g_meta:      resb GGUF_MAX_META * 48
cursor_save: resq 1
gg_err:      resb 1
safe_page:   resb 65536              ; zero-filled overrun sink
dims_scratch: resq GGUF_MAX_NDIMS
statbuf:     resb STAT_SIZE

section .text

; ---------------------------------------------------------------------------
; int64 gguf_load(const char *path)  -> rax = 0 ok / -1 fail
; ---------------------------------------------------------------------------
gguf_load:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov rbx, rdi                    ; path
    call sys_openat_ro
    test rax, rax
    js .fail
    mov r13, rax                    ; fd
    mov rdi, rax
    mov rsi, statbuf
    call sys_fstat
    test rax, rax
    js .fail_fd
    mov rdi, [statbuf+STAT_ST_SIZE]
    mov [g_size], rdi
    cmp rdi, 24
    jb .fail_unmap
    mov rsi, r13
    call sys_mmap_file
    test rax, rax
    js .fail_fd
    mov [g_base], rax
    mov r12, rax
    add rax, [g_size]
    jc .fail_unmap
    mov [g_end], rax
    mov rdi, r13
    call sys_close
    mov byte [big_endian], 0
    mov byte [gg_err], 0
    ; magic
    mov r12, [g_base]
    mov eax, 4
    call gg_take
    cmp dword [rsi], 'GGUF'
    jne .fail_unmap
    call gg_u32
    cmp eax, 0x02000000
    je .swap_ver
    cmp eax, 0x03000000
    jne .ver
.swap_ver:
    mov byte [big_endian], 1
    bswap eax
.ver:
    cmp eax, 2
    jb .fail_unmap
    cmp eax, 3
    ja .fail_unmap
    call gg_u64                      ; tensor_count
    mov [g_ntensors], rax
    cmp rax, GGUF_MAX_TENSORS
    ja .fail_unmap
    call gg_u64                      ; metadata_kv_count
    mov [g_nmeta], rax
    cmp rax, GGUF_MAX_META
    ja .fail_unmap
    ; ---- metadata pass ----
    xor r13d, r13d
.meta_loop:
    cmp r13, [g_nmeta]
    jae .meta_done
    call gg_string                  ; rsi=key ptr, rax=key len
    mov rdi, r13
    imul rdi, rdi, 48
    lea rdi, [g_meta+rdi]
    mov [rdi], rsi                  ; key_ptr
    mov [rdi+8], eax                ; key_len (low dword)
    call gg_u32                      ; value type
    mov [rdi+24], eax                ; val_type
    mov [rdi+28], eax                ; elem_type (default = val type)
    mov qword [rdi+32], 1            ; count
    mov [cursor_save], r12           ; remember position of value
    mov [rdi+16], r12                ; val_ptr (scalar) / header pos (array)
    cmp eax, VT_ARR
    jne .meta_scalar
    ; array: consume elem type + count ourselves so we can record them,
    ; then rewind and let skip_value do the real skip.
    call gg_u32                      ; elem type
    mov [rdi+28], eax
    mov [rdi+24], eax                ; val_type = elem type for arrays
    call gg_u64                      ; count
    mov [rdi+32], rax
    ; val_ptr -> first element = cursor after count
    mov [rdi+16], r12
    mov r12, [cursor_save]           ; rewind to array header
    mov edi, VT_ARR
    mov r8d, 64
    call skip_value
    jmp .meta_next
.meta_scalar:
    mov edi, eax
    mov r8d, 64
    call skip_value
.meta_next:
    inc r13
    jmp .meta_loop
.meta_done:
    ; ---- tensor records ----
    xor r13d, r13d
.tensor_loop:
    cmp r13, [g_ntensors]
    jae .tensor_done
    call gg_string                  ; rsi=name ptr, rax=name len
    mov rdi, r13
    imul rdi, rdi, 72
    lea rdi, [g_records+rdi]
    mov [rdi], rsi                  ; name_ptr
    ; pack name_len | ndims later; store len for now
    mov [rdi+8], eax
    call gg_u32                      ; n_dims
    cmp eax, 0
    je .fail_unmap
    cmp eax, GGUF_MAX_NDIMS
    ja .fail_unmap
    mov ebp, eax                    ; ndims
    xor ebx, ebx
.dim_loop:
    call gg_u64
    test rax, rax
    jle .fail_unmap
    mov [dims_scratch+rbx*8], rax
    inc ebx
    cmp ebx, ebp
    jb .dim_loop
    call gg_u32                      ; ggml type
    mov r14d, eax
    cmp eax, quant_count
    jae .t_unknown
    movzx ecx, word [quant+rax*4]    ; elems per block
    test ecx, ecx
    jz .t_unknown
    movzx r8d, word [quant+rax*4+2]  ; bytes per block
    ; total elems = prod(dims)
    mov rax, 1
    xor ebx, ebx
.elem_prod:
    imul rax, [dims_scratch+rbx*8]
    jc .fail_unmap
    inc ebx
    cmp ebx, ebp
    jb .elem_prod
    xor edx, edx
    div rcx                          ; rax = nblocks
    imul rax, r8
    jc .fail_unmap
    mov [rdi+32], rax                ; nbytes
    jmp .t_type
.t_unknown:
    mov rax, -1
    mov [rdi+32], rax
.t_type:
    mov dword [rdi+16], r14d          ; ggml_type dd at +16
    ; fill dims[4]: missing -> 1
    xor ebx, ebx
.dim_store:
    cmp ebx, ebp
    jb .have_dim
    mov qword [rdi+40+rbx*8], 1
    jmp .dim_next
.have_dim:
    mov rax, [dims_scratch+rbx*8]
    mov [rdi+40+rbx*8], rax
.dim_next:
    inc ebx
    cmp ebx, GGUF_MAX_NDIMS
    jb .dim_store
    ; pack ndims into high dword of +8
    mov ecx, [rdi+8]                 ; name_len
    mov eax, ebp                     ; ndims
    shl rax, 32
    or rcx, rax
    mov [rdi+8], rcx
    ; offset
    call gg_u64
    mov [rdi+24], rax
    ; alignment check
    mov rcx, [g_alignment]
    test rcx, rcx
    jz .no_align
    dec rcx
    test rax, rcx
    jnz .fail_unmap
.no_align:
    inc r13
    jmp .tensor_loop
.tensor_done:
    ; data section starts at cursor aligned up to g_alignment (default 32)
    call fetch_alignment
    mov rax, r12
    sub rax, [g_base]
    mov rdx, [g_alignment]
    test rdx, rdx
    jz .set_data
    lea rcx, [rdx-1]
    add rax, rcx
    neg rdx
    and rax, rdx
.set_data:
    mov [g_data_off], rax
    ; validate every tensor extent lies inside the payload region
    mov rcx, [g_size]
    sub rcx, rax                      ; payload bytes
    jc .fail_unmap
    xor r13d, r13d
.validate:
    cmp r13, [g_ntensors]
    jae .validated
    mov rdi, r13
    imul rdi, rdi, 72
    lea rdi, [g_records+rdi]
    mov rax, [rdi+24]                 ; offset
    cmp rax, rcx
    ja .fail_unmap
    mov rbx, [rdi+32]                 ; nbytes (-1 = unknown quant)
    cmp rbx, -1
    je .v_next
    add rax, rbx
    jc .fail_unmap
    cmp rax, rcx
    ja .fail_unmap
.v_next:
    inc r13
    jmp .validate
.validated:
    cmp byte [gg_err], 0
    jne .fail_unmap
    xor eax, eax
    jmp .out
.fail_fd:
    mov rdi, r13
    call sys_close
.fail_unmap:
    mov rdi, [g_base]
    test rdi, rdi
    jz .fail
    mov rsi, [g_size]
    call sys_munmap
    mov qword [g_base], 0
.fail:
    mov rax, -1
.out:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ---------------------------------------------------------------------------
; cursor helpers
;   gg_take(rax bytes) -> rsi = ptr ; rax preserved ; r12 advances
;   on overrun: gg_err=1, rsi -> zero page, r12 frozen (parse terminates)
; ---------------------------------------------------------------------------
gg_take:
    mov rsi, [g_end]
    sub rsi, r12
    cmp rax, rsi
    jbe .ok
    mov byte [gg_err], 1
    lea rsi, [safe_page]
    ret
.ok:
    mov rsi, r12
    add r12, rax
    ret

gg_u32:
    mov eax, 4
    call gg_take
    mov eax, [rsi]
    cmp byte [big_endian], 0
    je .r
    bswap eax
.r:
    ret

gg_u64:
    mov eax, 8
    call gg_take
    mov rax, [rsi]
    cmp byte [big_endian], 0
    je .r
    bswap rax
.r:
    ret

gg_string:
    call gg_u64                      ; len
    jmp gg_take                      ; rsi=ptr, rax=len

; edi = type, r8d = depth remaining. Skips one value incl. arrays.
skip_value:
    cmp edi, 12
    ja gguf_fail
    cmp edi, VT_STR
    je gg_string
    cmp edi, VT_ARR
    je .array
    movzx eax, byte [value_width+rdi]
    jmp gg_take
.array:
    test r8d, r8d
    jz gguf_fail
    call gg_u32                      ; elem type
    cmp eax, 12
    ja gguf_fail
    push rax
    call gg_u64                      ; count
    pop rdi
    cmp edi, VT_STR
    je .iter
    cmp edi, VT_ARR
    je .iter
    movzx ecx, byte [value_width+rdi]
    mul rcx
    jc gguf_fail
    jmp gg_take
.iter:
    test rax, rax
    jz .done
    push rbx
    push rbp
    mov rbx, rax
    mov ebp, edi
    dec r8d
.next:
    mov edi, ebp
    call skip_value
    dec rbx
    jnz .next
    inc r8d
    pop rbp
    pop rbx
.done:
    ret

gguf_fail:
    mov rax, -1
    ret

; fetch_alignment: g_alignment = general.alignment (u32) or 32 default.
fetch_alignment:
    mov qword [g_alignment], 32
    lea rdi, [rel k_align]
    mov esi, k_align_len
    call gguf_meta
    test rax, rax
    jz .done
    mov rsi, [rax+16]                 ; val_ptr -> u32
    mov eax, [rsi]
    cmp byte [big_endian], 0
    je .store
    bswap eax
.store:
    test eax, eax
    jz .done
    mov [g_alignment], rax
.done:
    ret

section .rodata
k_align: db 'general.alignment',0
k_align_len equ $-k_align-1

section .text
; ---------------------------------------------------------------------------
; void gguf_free(void)
; ---------------------------------------------------------------------------
gguf_free:
    mov rdi, [g_base]
    test rdi, rdi
    jz .done
    mov rsi, [g_size]
    call sys_munmap
    mov qword [g_base], 0
.done:
    ret

; ---------------------------------------------------------------------------
; rax = gguf_find(name_ptr rdi, name_len rsi) -> record or 0
; ---------------------------------------------------------------------------
gguf_find:
    push rbx
    push r12
    mov rbx, rdi
    mov r12, rsi
    xor r13d, r13d
.scan:
    cmp r13, [g_ntensors]
    jae .miss
    mov rdi, r13
    imul rdi, rdi, 72
    lea rdi, [g_records+rdi]
    mov ecx, [rdi+8]                 ; name_len (low dword)
    cmp rcx, r12
    jne .next
    mov rsi, [rdi]                   ; name bytes
    xor eax, eax
.cmp:
    cmp rax, r12
    jae .hit
    mov dl, [rbx+rax]
    cmp dl, [rsi+rax]
    jne .next
    inc rax
    jmp .cmp
.hit:
    mov rax, rdi
    pop r12
    pop rbx
    ret
.next:
    inc r13
    jmp .scan
.miss:
    xor eax, eax
    pop r12
    pop rbx
    ret

; rax = gguf_meta(key_ptr rdi, key_len rsi) -> meta record or 0
gguf_meta:
    push rbx
    push r12
    mov rbx, rdi
    mov r12, rsi
    xor r13d, r13d
.scan:
    cmp r13, [g_nmeta]
    jae .miss
    mov rdi, r13
    imul rdi, rdi, 48
    lea rdi, [g_meta+rdi]
    mov ecx, [rdi+8]
    cmp rcx, r12
    jne .next
    mov rsi, [rdi]
    xor eax, eax
.cmp:
    cmp rax, r12
    jae .hit
    mov dl, [rbx+rax]
    cmp dl, [rsi+rax]
    jne .next
    inc rax
    jmp .cmp
.hit:
    mov rax, rdi
    pop r12
    pop rbx
    ret
.next:
    inc r13
    jmp .scan
.miss:
    xor eax, eax
    pop r12
    pop rbx
    ret

; rax = host pointer to tensor bytes for record rdi
gguf_tensor:
    mov rax, [rdi+24]
    add rax, [g_data_off]
    add rax, [g_base]
    ret
