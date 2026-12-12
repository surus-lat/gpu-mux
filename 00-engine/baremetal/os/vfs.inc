; vfs.inc — VRAM Filesystem for Embedded Agent OS
; Part of gpu-mux M5: VRAM Filesystem & File Tools
;
; This implements a simple filesystem in GPU VRAM for agent workspaces.
; Each slot can have its own VFS mount with copy-on-write fork support.
;
; Design goals:
;   - Zero host involvement for file I/O
;   - COW forking in < 100 µs
;   - Per-slot isolation via tagged allocator
;   - Compatible with POSIX-like semantics
;
; Reference: GCPU sandbox/README.md "VRAM file system"

%ifndef VFS_INC
%define VFS_INC

; ============================================================================
; Constants
; ============================================================================

%define VFS_MAX_INODES          65536       ; 64K files per slot
%define VFS_MAX_NAME_LEN        255         ; Max filename length
%define VFS_BLOCK_SIZE          4096        ; 4 KiB blocks
%define VFS_MAX_BLOCKS          262144      ; 1 GiB max per workspace
%define VFS_MAX_PATH_LEN        4096        ; Max path length
%define VFS_MAX_FDS             256         ; Max open files per agent
%define VFS_BLOCKS_PER_INDIRECT 1024        ; Block indices per indirect block

; Inode types (compatible with POSIX S_IF* >> 12)
%define VFS_TYPE_REG            0x8         ; Regular file
%define VFS_TYPE_DIR            0x4         ; Directory
%define VFS_TYPE_LNK            0xA         ; Symbolic link

; Open flags
%define VFS_O_RDONLY            0x0000
%define VFS_O_WRONLY            0x0001
%define VFS_O_RDWR              0x0002
%define VFS_O_CREAT             0x0040
%define VFS_O_EXCL              0x0080
%define VFS_O_TRUNC             0x0200
%define VFS_O_APPEND            0x0400

; Seek modes
%define VFS_SEEK_SET            0
%define VFS_SEEK_CUR            1
%define VFS_SEEK_END            2

; Error codes (negative)
%define VFS_OK                  0
%define VFS_ENOENT              -2          ; No such file or directory
%define VFS_EEXIST              -17         ; File exists
%define VFS_ENOTDIR             -20         ; Not a directory
%define VFS_EISDIR              -21         ; Is a directory
%define VFS_EINVAL              -22         ; Invalid argument
%define VFS_ENFILE              -23         ; Too many open files
%define VFS_ENOSPC              -28         ; No space left
%define VFS_ENAMETOOLONG        -36         ; File name too long
%define VFS_ENOTEMPTY           -39         ; Directory not empty

; ============================================================================
; Data Structures
; ============================================================================

struc vfs_inode_t
    .type:              resb 1          ; VFS_TYPE_*
    .flags:             resb 1          ; Reserved flags
    .nlink:             resw 1          ; Link count
    .size:              resq 1          ; File size in bytes
    .blocks:            resd 1          ; Number of allocated blocks
    .block_direct:      resd 12         ; Direct block indices (48 KiB)
    .block_indirect:    resd 1          ; Single indirect block
    .block_dindirect:   resd 1          ; Double indirect block
    .refcount:          resd 1          ; COW reference count
    .ctime:             resq 1          ; Creation time (nanoseconds since boot)
    .mtime:             resq 1          ; Modification time
    .atime:             resq 1          ; Access time
    .name_hash:         resq 1          ; FNV-1a hash of full path
    .padding:           resb 16         ; Align to 128 bytes
endstruc
%define VFS_INODE_SIZE      128

struc vfs_dirent_t
    .inode_idx:         resd 1          ; Inode index
    .rec_len:           resw 1          ; Record length (for variable names)
    .name_len:          resb 1          ; Name length
    .file_type:         resb 1          ; VFS_TYPE_*
    .name:              resb VFS_MAX_NAME_LEN+1  ; Null-terminated name
endstruc
%define VFS_DIRENT_SIZE     264

struc vfs_fd_t
    .inode_idx:         resd 1          ; Inode index
    .flags:             resd 1          ; Open flags
    .pos:               resq 1          ; Current position
    .refcount:          resd 1          ; For dup()
    .padding:           resd 1
endstruc
%define VFS_FD_SIZE         24

struc vfs_mount_t
    .slot_id:           resd 1          ; Owning slot
    .flags:             resd 1          ; Mount flags
    .root_inode:        resd 1          ; Root directory inode (always 0)
    .inode_count:       resd 1          ; Number of allocated inodes
    .block_count:       resd 1          ; Number of allocated blocks
    .free_inodes:       resd 1          ; Free inode count
    .free_blocks:       resd 1          ; Free block count
    .inode_bitmap:      resq 1          ; Pointer to inode allocation bitmap
    .inodes:            resq 1          ; Pointer to inode array (VRAM)
    .block_bitmap:      resq 1          ; Pointer to block allocation bitmap
    .blocks_base:       resq 1          ; Base VA of data blocks (VRAM)
    .cow_parent:        resq 1          ; If forked, pointer to parent mount
    .cow_dirty_blocks:  resq 1          ; Bitmap of blocks modified since fork
    .cow_dirty_inodes:  resq 1          ; Bitmap of inodes modified since fork
    .cow_generation:    resd 1          ; Fork generation counter
    .padding:           resd 3
endstruc
%define VFS_MOUNT_SIZE      96

struc vfs_agent_ctx_t
    .mount:             resq 1          ; Pointer to vfs_mount_t
    .cwd_inode:         resd 1          ; Current working directory inode
    .umask:             resw 1          ; File creation mask
    .padding:           resw 1
    .fd_table:          resq 1          ; Pointer to fd array [VFS_MAX_FDS]
    .fd_bitmap:         resq 1          ; Which fds are in use
endstruc
%define VFS_AGENT_CTX_SIZE  32

; ============================================================================
; Public API (all functions use SysV ABI: rdi, rsi, rdx, rcx, r8, r9)
; ============================================================================

; Initialize a new VFS mount for a slot
; rdi = slot_id
; rsi = vram_quota_bytes (max filesystem size)
; Returns: rax = pointer to vfs_mount_t, or 0 on error
extern vfs_mount_init

; Destroy a VFS mount and free all resources
; rdi = pointer to vfs_mount_t
extern vfs_mount_destroy

; Fork a mount (COW copy)
; rdi = pointer to source vfs_mount_t
; rsi = new slot_id
; Returns: rax = pointer to new vfs_mount_t, or 0 on error
extern vfs_mount_fork

; ============================================================================
; File Operations
; ============================================================================

; Open a file
; rdi = vfs_agent_ctx_t*
; rsi = path (null-terminated)
; rdx = flags (VFS_O_*)
; rcx = mode (for O_CREAT, ignored otherwise)
; Returns: rax = fd (>= 0) or error (< 0)
extern vfs_open

; Close a file descriptor
; rdi = vfs_agent_ctx_t*
; rsi = fd
; Returns: rax = 0 on success, error on failure
extern vfs_close

; Read from a file
; rdi = vfs_agent_ctx_t*
; rsi = fd
; rdx = buffer pointer
; rcx = count
; Returns: rax = bytes read (>= 0) or error (< 0)
extern vfs_read

; Write to a file
; rdi = vfs_agent_ctx_t*
; rsi = fd
; rdx = buffer pointer
; rcx = count
; Returns: rax = bytes written (>= 0) or error (< 0)
extern vfs_write

; Seek in a file
; rdi = vfs_agent_ctx_t*
; rsi = fd
; rdx = offset
; rcx = whence (VFS_SEEK_*)
; Returns: rax = new position or error
extern vfs_lseek

; Get file status
; rdi = vfs_agent_ctx_t*
; rsi = path
; rdx = stat buffer (vfs_stat_t*)
; Returns: rax = 0 on success, error on failure
extern vfs_stat

; Get file status by fd
; rdi = vfs_agent_ctx_t*
; rsi = fd
; rdx = stat buffer
; Returns: rax = 0 on success, error on failure
extern vfs_fstat

; ============================================================================
; Directory Operations
; ============================================================================

; Create a directory
; rdi = vfs_agent_ctx_t*
; rsi = path
; rdx = mode
; Returns: rax = 0 on success, error on failure
extern vfs_mkdir

; Remove a directory
; rdi = vfs_agent_ctx_t*
; rsi = path
; Returns: rax = 0 on success, error on failure
extern vfs_rmdir

; Open a directory for reading
; rdi = vfs_agent_ctx_t*
; rsi = path
; Returns: rax = fd or error
extern vfs_opendir

; Read a directory entry
; rdi = vfs_agent_ctx_t*
; rsi = fd (from opendir)
; rdx = vfs_dirent_t* buffer
; Returns: rax = 1 if entry read, 0 if end, < 0 on error
extern vfs_readdir

; ============================================================================
; Path Operations
; ============================================================================

; Unlink (delete) a file
; rdi = vfs_agent_ctx_t*
; rsi = path
; Returns: rax = 0 on success, error on failure
extern vfs_unlink

; Rename a file or directory
; rdi = vfs_agent_ctx_t*
; rsi = old_path
; rdx = new_path
; Returns: rax = 0 on success, error on failure
extern vfs_rename

; Create a symbolic link
; rdi = vfs_agent_ctx_t*
; rsi = target
; rdx = linkpath
; Returns: rax = 0 on success, error on failure
extern vfs_symlink

; Read a symbolic link
; rdi = vfs_agent_ctx_t*
; rsi = path
; rdx = buffer
; rcx = buffer size
; Returns: rax = length of link content, or error
extern vfs_readlink

; Change current working directory
; rdi = vfs_agent_ctx_t*
; rsi = path
; Returns: rax = 0 on success, error on failure
extern vfs_chdir

; Get current working directory
; rdi = vfs_agent_ctx_t*
; rsi = buffer
; rdx = buffer size
; Returns: rax = pointer to buffer on success, 0 on error
extern vfs_getcwd

; ============================================================================
; COW Support
; ============================================================================

; Check if a block needs to be copied before write (COW)
; rdi = vfs_mount_t*
; rsi = block_idx
; Returns: rax = 1 if COW needed, 0 if already private
extern vfs_cow_check_block

; Perform COW copy of a block
; rdi = vfs_mount_t*
; rsi = block_idx
; Returns: rax = new block index, or error
extern vfs_cow_copy_block

; ============================================================================
; Internal Helpers (not part of public API)
; ============================================================================

; Resolve path to inode
; rdi = vfs_agent_ctx_t*
; rsi = path
; rdx = flags (follow symlinks, etc.)
; Returns: rax = inode index, or error
extern vfs_path_resolve

; Allocate an inode
; rdi = vfs_mount_t*
; Returns: rax = inode index, or error
extern vfs_inode_alloc

; Free an inode
; rdi = vfs_mount_t*
; rsi = inode index
extern vfs_inode_free

; Allocate a block
; rdi = vfs_mount_t*
; Returns: rax = block index, or error
extern vfs_block_alloc

; Free a block
; rdi = vfs_mount_t*
; rsi = block index
extern vfs_block_free

; ============================================================================
; FNV-1a Hash (for path hashing)
; ============================================================================

%define FNV_OFFSET_BASIS    0xcbf29ce484222325
%define FNV_PRIME           0x100000001b3

; Hash a null-terminated string
; rdi = string pointer
; Returns: rax = 64-bit hash
extern vfs_fnv1a_hash

%endif ; VFS_INC
