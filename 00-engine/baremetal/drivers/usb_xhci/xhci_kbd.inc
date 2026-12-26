; ============================================================================
; drivers/usb_xhci/xhci_kbd.inc - Flat-Binary Polled xHCI USB Boot Keyboard
;
; Pure x86-64 NASM, 100% PIC-safe, zero section directives (usable inside flat
; BOOTX64.EFI / BOOTX64_QWEN35.EFI). Drives Intel Lynx Point / C220 (8086:8c31),
; standard PCIe xHCI controllers, and QEMU qemu-xhci after ExitBootServices.
;
; Expects from loader.asm / discovery.inc / state.inc:
;   xhci_count, xhci_ecam[2], xhci_bar0[2] (BAR0 already mapped UC by build_tables)
;   xhci_dma_pa (XK_DMA_PAGES * 4 KiB physical DMA block < 4 GiB, 4 KiB aligned)
;
; Prints one line per controller, e.g.
;   USB: xHCI 7a60 spad 31 ports 26 p2:n p4:K
; (see the step codes at XS_STEP) so a boot log shows why no keyboard was found.

; Public API:
;   xhci_kbd_init() -> initializes first xHCI with a HID boot keyboard
;   xhci_kbd_poll() -> returns next ASCII / virtual keycode in al (0 if none)
; ============================================================================

; DMA block layout relative to [xhci_dma_pa]: 256 KiB of rings/contexts/state,
; then up to 1023 scratchpad pages (HCSPARAMS2 allows 1023; Intel PCHs use many).
%define XK_DCBAA        0x00000         ; 4 KiB: Device Context Base Address Array
%define XK_ERST         0x01000         ; 4 KiB: Event Ring Segment Table
%define XK_CMD          0x02000         ; 4 KiB: Command Ring (256 * 16B TRBs)
%define XK_EVT          0x03000         ; 4 KiB: Event Ring (256 * 16B TRBs)
%define XK_INCTX        0x04000         ; 4 KiB: Input Context
%define XK_DEVCTX       0x05000         ; 4 KiB: Output Device Context (slot)
%define XK_EP0R         0x06000         ; 4 KiB: EP0 Transfer Ring
%define XK_INTR         0x07000         ; 4 KiB: Interrupt IN Transfer Ring
%define XK_BUF          0x08000         ; 4 KiB: Descriptor / HID Report DMA buffer (+0 desc, +0x800 rpt)
%define XK_RPT_OFF      0x08800         ; 8-byte HID Boot Keyboard Report buffer
%define XK_EP0R2        0x09000         ; 4 KiB: EP0 ring of a device behind a hub
%define XK_DEVCTX2      0x0A000         ; 4 KiB: Output Device Context of that device
%define XK_ST           0x30000         ; 4 KiB: Controller runtime state
%define XK_SPA          0x31000         ; 8 KiB: Scratchpad Buffer Array (1023 pointers)
%define XK_FIXED        0x40000         ; bytes zeroed per controller
%define XK_SPAD         0x40000         ; Scratchpad pages (4 KiB each)
%define XK_SPAD_MAX     1023
%define XK_DMA_PAGES    ((XK_SPAD/4096)+XK_SPAD_MAX+1)
xhci_dma_pages equ XK_DMA_PAGES
XK_SCAN_PASSES equ 8                    ; 300 ms + 7 * 250 ms = ~2 s worst case

; State offsets relative to DMA base + XK_ST
%define XS_MMIO         0x00            ; qword MMIO base
%define XS_OP           0x08            ; qword Operational regs base
%define XS_RT           0x10            ; qword Runtime regs base
%define XS_DB           0x18            ; qword Doorbell array base
%define XS_CSZ          0x20            ; dword Context size (32 or 64)
%define XS_MAXPORTS     0x24            ; dword MaxPorts
%define XS_MAXSLOTS     0x28            ; dword MaxSlots
%define XS_SLOT         0x2C            ; dword Active keyboard slot ID
%define XS_CMD_IDX      0x30            ; dword Command ring enqueue index
%define XS_CMD_CYC      0x34            ; dword Command ring cycle bit (0/1)
%define XS_EVT_IDX      0x38            ; dword Event ring dequeue index
%define XS_EVT_CYC      0x3C            ; dword Event ring cycle bit (0/1)
%define XS_EP0_IDX      0x40            ; dword EP0 ring enqueue index
%define XS_EP0_CYC      0x44            ; dword EP0 ring cycle bit
%define XS_INT_IDX      0x48            ; dword INT-IN ring enqueue index
%define XS_INT_CYC      0x4C            ; dword INT-IN ring cycle bit
%define XS_INT_DCI      0x50            ; dword INT-IN DCI (2..31)
%define XS_INT_MPS      0x54            ; dword INT-IN Max Packet Size
%define XS_INT_LEN      0x58            ; dword HID report read length (8)
%define XS_EV_LO        0x60            ; qword Last captured Event TRB param
%define XS_EV_STS       0x68            ; dword Last Event TRB status
%define XS_EV_CTL       0x6C            ; dword Last Event TRB control
%define XS_STEP         0x70            ; dword enumeration step (for the USB: report line)
%define XS_SCAN         0x74            ; dword port-scan passes done
%define XS_SEEN         0x78            ; 32-byte (256-bit) bitmask of ports examined (no keyboard)
%define XS_NEED_RST     0x98            ; 32-byte (256-bit) bitmask of ports needing reset before retry
; Current device record (what xk_ctrl_xfer / xk_enum use): XS_SLOT, XS_EP0_IDX,
; XS_EP0_CYC plus these pointers. The second record (XS_H_*) parks a hub while
; the device behind it is enumerated; xk_swap exchanges the two.
%define XS_EP0RING      0xB8            ; qword EP0 transfer ring of the current device
%define XS_DEVCTXP      0xC0            ; qword its Output Device Context
%define XS_H_SLOT       0xC8
%define XS_H_IDX        0xCC
%define XS_H_CYC        0xD0
%define XS_H_RING       0xD8
%define XS_H_CTX        0xE0
; xk_enum inputs/outputs
%define XS_D_SPEED      0xE8            ; dword 1=FS 2=LS 3=HS 4=SS
%define XS_D_RPORT      0xEC            ; dword root hub port
%define XS_D_ROUTE      0xF0            ; dword route string (slot ctx dword0 bits 19:0)
%define XS_D_TT         0xF4            ; dword TT hub slot (7:0) | TT port (15:8)
%define XS_D_CC         0xF8            ; dword completion code of the failed step
%define XS_D_HPORT      0xFC            ; dword hub port being handled (0 = root port)

XE_KBD   equ 0                          ; xk_enum results
XE_HUB   equ 1
XE_OTHER equ 2
XE_ERR   equ 3

; Step codes in the report line: p<port>:<code>
;   K keyboard  n not a boot keyboard  r port reset/enable failed
;   hub  a USB2 hub on a root port; its ports follow as p<port>.<hub port>:<code>
;   e<step>c<cc> transfer/command failed (cc = xHCI completion code)
%define XST_SLOT        2
%define XST_ADDR        3
%define XST_DEV8        4
%define XST_EVAL        5
%define XST_CFG9        6
%define XST_CFG         7
%define XST_SETCFG      9
%define XST_CFGEP       10
%define XST_HUBD        11              ; hub descriptor
%define XST_HSTAT       12              ; hub port GET_STATUS

%define XK_PORTSC_KEEP  ((1<<0)|(1<<9)|(0xF<<10)|(7<<25))
%define XK_PORTSC_CLR   (0x7F<<17)

; Microsecond delay. Uses the ACPI PM timer (3.579545 MHz) when the FADT has one;
; port 0x80 reads (~1 us each on legacy chipsets, unreliable on modern PCHs)
; are only the fallback. ecx = us (<= 1,000,000). Preserves all registers.
xk_udelay:
    push rax
    push rcx
    push rdx
    push rsi
    push r8
    test ecx,ecx
    jz .done
    movzx edx,word [timer_port]
    test edx,edx
    jz .p80
    imul rsi,rcx,3665                   ; ticks = us * 3.5791 (3665/1024)
    shr rsi,10
    inc esi
    mov r8d,ecx
    shl r8,4                            ; bounded poll budget (~16 I/O reads/us) if PM timer stalls
    add r8,1024
    in eax,dx
    mov ecx,eax
.pm:
    pause
    in eax,dx
    sub eax,ecx
    and eax,0xffffff
    cmp eax,esi
    jae .done
    dec r8
    jnz .pm
    jmp .done
.p80:
    in al,0x80
    dec ecx
    jnz .p80
.done:
    pop r8
    pop rsi
    pop rdx
    pop rcx
    pop rax
    ret

xk_mdelay:
    ; ecx = ms
    push rdx
    push rcx
    mov edx,ecx
    test edx,edx
    jz .done
.lp:
    mov ecx,1000
    call xk_udelay
    dec edx
    jnz .lp
.done:
    pop rcx
    pop rdx
    ret

; Report helpers for the one-line USB: status (all preserve every GPR).
%macro XK_SAVE 0
    push rax
    push rcx
    push rdx
    push rsi
    push rdi
    push r8
    push r9
    push r10
    push r11
%endmacro
%macro XK_REST 0
    pop r11
    pop r10
    pop r9
    pop r8
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rax
%endmacro
xk_say:                                 ; rdi = zero-terminated string
    XK_SAVE
    call puts
    XK_REST
    ret
xk_dec:                                 ; eax = unsigned value
    XK_SAVE
    mov eax,eax
    call print_dec
    XK_REST
    ret
xk_chr:                                 ; al = character
    XK_SAVE
    call emit
    XK_REST
    ret
xk_hex4:                                ; ax = 16-bit value
    XK_SAVE
    mov edx,eax
    mov ecx,4
.h:
    rol dx,4
    mov eax,edx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .e
    add al,'a'-'0'-10
.e:
    call emit
    loop .h
    XK_REST
    ret
; " p<port>:" prefix for port r12d
xk_port_tag:
    XK_SAVE
    mov al,' '
    call emit
    mov al,'p'
    call emit
    mov eax,r12d
    call print_dec
    mov eax,[r14+XS_D_HPORT]
    test eax,eax
    jz .root
    push rax
    mov al,'.'
    call emit
    pop rax
    call print_dec
.root:
    mov al,':'
    call emit
    XK_REST
    ret
; "e<step>c<cc>" from XS_STEP / XS_D_CC
xk_print_err:
    XK_SAVE
    mov al,'e'
    call emit
    mov eax,[r14+XS_STEP]
    call print_dec
    mov al,'c'
    call emit
    mov eax,[r14+XS_D_CC]
    and eax,0xff
    call print_dec
    XK_REST
    ret

; xk_mmio_wait(rdi=addr, esi=mask, edx=val, ecx=timeout_ms) -> eax 0=ok, 1=timeout
xk_mmio_wait:
    push r8
    imul r8d,ecx,10                     ; 100 us steps
.lp:
    mov eax,[rdi]
    and eax,esi
    cmp eax,edx
    je .ok
    push rcx
    mov ecx,100
    call xk_udelay
    pop rcx
    dec r8d
    jnz .lp
    mov eax,1
    pop r8
    ret
.ok:
    xor eax,eax
    pop r8
    ret

; xk_ring_enq(rdi=ring_base, rsi=&idx_cyc, r8=param, r9d=status, r10d=ctrl_no_cyc)
xk_ring_enq:
    push rbx
    push rcx
    mov ebx,[rsi]                       ; idx (0..254)
    mov ecx,[rsi+4]                     ; cyc (0/1)
    mov eax,ebx
    shl eax,4
    mov [rdi+rax],r8
    mov [rdi+rax+8],r9d
    mov edx,r10d
    or edx,ecx
    sfence
    mov [rdi+rax+12],edx
    inc ebx
    cmp ebx,255
    jb .store
    ; Toggle Link TRB at slot 255
    mov [rdi+255*16],rdi
    mov dword [rdi+255*16+8],0
    mov edx,(6<<10)|(1<<1)              ; TRB_LINK | Toggle Cycle
    or edx,ecx
    sfence
    mov [rdi+255*16+12],edx
    xor ebx,ebx
    xor ecx,1
.store:
    mov [rsi],ebx
    mov [rsi+4],ecx
    pop rcx
    pop rbx
    ret

; xk_evt_pop(r14=st_base, r15=dma_base) -> eax=1 got event (stored in XS_EV_*), 0=empty
xk_evt_pop:
    push rbx
    push rcx
    push rdx
    mov ebx,[r14+XS_EVT_IDX]
    mov ecx,[r14+XS_EVT_CYC]
    mov eax,ebx
    shl eax,4
    lea rdx,[r15+XK_EVT+rax]
    lfence
    mov eax,[rdx+12]
    and eax,1
    cmp eax,ecx
    jne .empty
    mov rax,[rdx]
    mov [r14+XS_EV_LO],rax
    mov eax,[rdx+8]
    mov [r14+XS_EV_STS],eax
    mov eax,[rdx+12]
    mov [r14+XS_EV_CTL],eax
    inc ebx
    cmp ebx,256
    jb .upd
    xor ebx,ebx
    xor ecx,1
.upd:
    mov [r14+XS_EVT_IDX],ebx
    mov [r14+XS_EVT_CYC],ecx
    ; Advance Interrupter 0 ERDP (RT + 0x38) | EHB (bit 3)
    mov eax,ebx
    shl eax,4
    lea rax,[r15+XK_EVT+rax]
    or rax,8
    mov rdx,[r14+XS_RT]
    mov [rdx+0x38],rax
    ; Clear EINT in USBSTS and IP in IMAN
    mov rdx,[r14+XS_OP]
    mov dword [rdx+4],8
    mov rdx,[r14+XS_RT]
    mov eax,[rdx+0x20]
    or eax,1
    mov [rdx+0x20],eax
    mov eax,1
    pop rdx
    pop rcx
    pop rbx
    ret
.empty:
    xor eax,eax
    pop rdx
    pop rcx
    pop rbx
    ret

; xk_wait_evt(r14=st, r15=dma, edi=want_trb_type, ecx=timeout_ms) -> eax=cc (0=ok, 0xff=timeout)
xk_wait_evt:
    push rbx
    push r8
    mov ebx,edi
    imul r8d,ecx,10                     ; 100 us steps
.lp:
    call xk_evt_pop
    test eax,eax
    jz .nap
    mov eax,[r14+XS_EV_CTL]
    shr eax,10
    and eax,0x3f
    cmp eax,ebx
    jne .lp
    mov eax,[r14+XS_EV_STS]
    shr eax,24
    cmp eax,1                           ; CC_SUCCESS
    je .ok
    cmp eax,13                          ; CC_SHORT_PKT
    je .ok
    pop r8
    pop rbx
    ret
.ok:
    xor eax,eax
    pop r8
    pop rbx
    ret
.nap:
    push rcx
    mov ecx,100
    call xk_udelay
    pop rcx
    dec r8d
    jnz .lp
    mov eax,0xff
    pop r8
    pop rbx
    ret

; xk_cmd(r14=st, r15=dma, r8=param, r9d=sts, r10d=ctrl) -> eax=cc (0=ok)
xk_cmd:
    lea rdi,[r15+XK_CMD]
    lea rsi,[r14+XS_CMD_IDX]
    call xk_ring_enq
    mov rax,[r14+XS_DB]
    mov dword [rax],0                   ; Host Controller Command Doorbell
    mov edi,33                          ; TRB_CMD_COMP
    mov ecx,1000
    jmp xk_wait_evt

; xk_ctrl_xfer(r14=st, r15=dma, r8=setup_qword, r9d=data_len, r10d=dir_in(1/0)) -> eax=cc
xk_ctrl_xfer:
    push rbx
    push r12
    push r13
    mov rbx,r8                          ; setup 8B
    mov r12d,r9d                        ; data_len
    mov r13d,r10d                       ; dir_in
    ; 1. Setup Stage TRB (type=2, IDT=1<<6)
    mov rdi,[r14+XS_EP0RING]
    lea rsi,[r14+XS_EP0_IDX]
    mov r8,rbx
    mov r9d,8                           ; TRB transfer length = 8
    mov r10d,(2<<10)|(1<<6)             ; TRB_SETUP | IDT
    test r12d,r12d
    jz .no_trt
    mov eax,2                           ; TRT = OUT data stage
    test r13d,r13d
    jz .set_trt
    mov eax,3                           ; TRT = IN data stage
.set_trt:
    shl eax,16
    or r10d,eax
.no_trt:
    call xk_ring_enq
    ; 2. Optional Data Stage TRB (type=3)
    test r12d,r12d
    jz .status
    mov rdi,[r14+XS_EP0RING]
    lea rsi,[r14+XS_EP0_IDX]
    lea r8,[r15+XK_BUF]
    mov r9d,r12d
    mov r10d,(3<<10)                    ; TRB_DATA
    test r13d,r13d
    jz .enq_data
    or r10d,(1<<16)                     ; DIR = IN
.enq_data:
    call xk_ring_enq
.status:
    ; 3. Status Stage TRB (type=4, IOC=1<<5; DIR opposite of data, or IN if no data)
    mov rdi,[r14+XS_EP0RING]
    lea rsi,[r14+XS_EP0_IDX]
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(4<<10)|(1<<5)             ; TRB_STATUS | IOC
    test r12d,r12d
    jz .st_in
    test r13d,r13d
    jnz .enq_st                         ; IN data -> OUT status (DIR=0)
.st_in:
    or r10d,(1<<16)                     ; DIR = IN
.enq_st:
    call xk_ring_enq
    ; Ring slot doorbell for DCI 1 (EP0)
    mov eax,[r14+XS_SLOT]
    mov rdx,[r14+XS_DB]
    mov dword [rdx+rax*4],1
    mov edi,32                          ; TRB_XFER_EVT
    mov ecx,1000
    call xk_wait_evt
    pop r13
    pop r12
    pop rbx
    ret

; xk_arm_int(r14=st, r15=dma) - enqueue 1 Normal TRB on INT-IN ring + ring doorbell
xk_arm_int:
    lea rdi,[r15+XK_INTR]
    lea rsi,[r14+XS_INT_IDX]
    lea r8,[r15+XK_RPT_OFF]
    mov r9d,[r14+XS_INT_LEN]
    mov r10d,(1<<10)|(1<<5)|(1<<2)      ; TRB_NORMAL | IOC | ISP
    call xk_ring_enq
    mov eax,[r14+XS_SLOT]
    mov edx,[r14+XS_INT_DCI]
    mov rcx,[r14+XS_DB]
    mov [rcx+rax*4],edx
    ret

; ----------------------------------------------------------------------------
; xhci_kbd_init() - Probe detected xHCI controllers for a USB Boot Keyboard
; ----------------------------------------------------------------------------
xhci_kbd_init:
    push rbx
    push rbp
    push r12
    push r13
    push r14
    push r15
    mov byte [xhci_active],0
    mov dword [xhci_kbuf_head],0
    mov dword [xhci_kbuf_tail],0
    mov qword [xhci_prev_rep],0
    mov byte [xhci_mods],0

    mov r15,[xhci_dma_pa]
    test r15,r15
    jz .no_dma
    cmp dword [xhci_count],0
    je .no_ctrl

    xor ebp,ebp                         ; controller index
.next_ctrl:
    cmp ebp,[xhci_count]
    jae .done
    lea rax,[xhci_ecam]
    mov r12,[rax+rbp*8]
    lea rax,[xhci_bar0]
    mov r13,[rax+rbp*8]
    test r12,r12
    jz .ctrl_skip
    test r13,r13
    jz .ctrl_skip

    ; Zero rings, contexts, state and the scratchpad array
    mov rdi,r15
    xor eax,eax
    mov ecx,XK_FIXED/8
    rep stosq
    lea r14,[r15+XK_ST]
    mov [r14+XS_MMIO],r13

    ; Intel Lynx Point / Panther Point / C220 (8086:8c31 etc.) USB2/USB3 port routing
    cmp word [r12],0x8086
    jne .no_intel_route
    mov ax,[r12+2]
    cmp ax,0x1e31
    je .intel_rt
    cmp ax,0x8c31
    je .intel_rt
    cmp ax,0x8cb1
    je .intel_rt
    cmp ax,0x8d31                       ; X99 / C610
    je .intel_rt
    cmp ax,0x9c31
    je .intel_rt
    cmp ax,0x9cb1
    jne .no_intel_route
.intel_rt:
    mov eax,[r12+0xdc]                  ; USB3PRM
    mov [r12+0xd8],eax                  ; USB3_PSSEN
    mov eax,[r12+0xd4]                  ; XUSB2PRM
    mov [r12+0xd0],eax                  ; XUSB2PR: route USB2 ports to xHCI
.no_intel_route:

    ; Enable PCI Memory Space + Bus Master (0x0006)
    mov ax,[r12+4]
    or ax,6
    mov [r12+4],ax

    lea rdi,[k_xk_hdr]
    call xk_say
    mov ax,[r12+2]                      ; PCI device id
    call xk_hex4

    ; Parse Capability registers
    movzx eax,byte [r13]                ; CAPLENGTH
    lea rax,[r13+rax]
    mov [r14+XS_OP],rax
    mov eax,[r13+4]                     ; HCSPARAMS1
    mov ecx,eax
    and ecx,0xff
    mov [r14+XS_MAXSLOTS],ecx
    shr eax,24
    mov [r14+XS_MAXPORTS],eax
    mov eax,[r13+0x10]                  ; HCCPARAMS1
    mov ebx,eax
    mov ecx,32
    test eax,4
    jz .csz32
    mov ecx,64
.csz32:
    mov [r14+XS_CSZ],ecx
    mov eax,[r13+0x14]                  ; DBOFF
    and eax,~3
    lea rax,[r13+rax]
    mov [r14+XS_DB],rax
    mov eax,[r13+0x18]                  ; RTSOFF
    and eax,~0x1f
    lea rax,[r13+rax]
    mov [r14+XS_RT],rax

    ; BIOS -> OS ownership handoff (USBLEGSUP extended cap ID=1)
    mov eax,ebx
    shr eax,16
    jz .no_handoff
    lea rdx,[r13+rax*4]
.ext_lp:
    mov eax,[rdx]
    cmp al,1
    jne .ext_next
    or dword [rdx],(1<<24)              ; HC OS Owned Semaphore
    mov rdi,rdx
    mov esi,(1<<16)                     ; HC BIOS Owned Semaphore
    xor edx,edx
    mov ecx,1000
    call xk_mmio_wait
    mov rdx,rdi
    and dword [rdx],~(1<<16)
    mov eax,[rdx+4]                     ; USBLEGCTLSTS: disable SMIs
    and eax,0x000e0000
    or eax,0xe0000000
    mov [rdx+4],eax
    jmp .no_handoff
.ext_next:
    movzx eax,ah
    test eax,eax
    jz .no_handoff
    lea rdx,[rdx+rax*4]
    jmp .ext_lp
.no_handoff:

    ; Halt and reset xHCI controller
    mov rbx,[r14+XS_OP]
    and dword [rbx],~1                  ; Run/Stop = 0
    lea rdi,[rbx+4]
    mov esi,1                           ; HCHalted
    mov edx,1
    mov ecx,200
    call xk_mmio_wait
    lea rdi,[k_xk_halt]
    test eax,eax
    jnz .ctrl_fail
    or dword [rbx],2                    ; HCRST = 1
    mov ecx,2                           ; Intel: no register access for 1 ms after HCRST
    call xk_mdelay
    mov rdi,rbx
    mov esi,2
    xor edx,edx
    mov ecx,1000
    call xk_mmio_wait
    lea rdi,[k_xk_rst]
    test eax,eax
    jnz .ctrl_fail
    lea rdi,[rbx+4]
    mov esi,(1<<11)                     ; CNR = 0
    xor edx,edx
    mov ecx,1000
    call xk_mmio_wait
    lea rdi,[k_xk_cnr]
    test eax,eax
    jnz .ctrl_fail

    ; Configure MaxSlotsEn (cap at 32)
    mov eax,[r14+XS_MAXSLOTS]
    cmp eax,32
    jbe .ms_ok
    mov eax,32
.ms_ok:
    mov [rbx+0x38],eax                  ; CONFIG

    ; Scratchpad buffers from HCSPARAMS2 (up to 32 pages)
    mov eax,[r13+8]
    mov ecx,eax
    shr ecx,21
    and ecx,0x1f
    shl ecx,5
    shr eax,27
    or ecx,eax
    lea rdi,[k_xk_spad]
    call xk_say
    mov eax,ecx
    call xk_dec
    test ecx,ecx
    jz .no_spad
    push rcx                            ; zero the scratchpad pages in use
    lea rdi,[r15+XK_SPAD]
    shl ecx,9                           ; pages * 4096 / 8
    xor eax,eax
    rep stosq
    pop rcx
    lea rdi,[r15+XK_SPA]
    mov [r15+XK_DCBAA],rdi              ; DCBAA[0] = scratchpad buffer array
    lea rax,[r15+XK_SPAD]
.sp_lp:
    mov [rdi],rax
    add rdi,8
    add rax,4096
    dec ecx
    jnz .sp_lp
.no_spad:

    ; Program DCBAAP & CRCR
    lea rax,[r15+XK_DCBAA]
    mov [rbx+0x30],rax
    lea rax,[r15+XK_CMD]
    or rax,1                            ; RCS = 1
    mov [rbx+0x18],rax
    mov dword [r14+XS_CMD_IDX],0
    mov dword [r14+XS_CMD_CYC],1

    ; Program Event Ring (ERST + Interrupter 0)
    lea rax,[r15+XK_EVT]
    mov [r15+XK_ERST],rax
    mov dword [r15+XK_ERST+8],256
    mov dword [r15+XK_ERST+12],0
    mov dword [r14+XS_EVT_IDX],0
    mov dword [r14+XS_EVT_CYC],1
    mov rdx,[r14+XS_RT]
    mov dword [rdx+0x28],1              ; ERSTSZ = 1
    mov [rdx+0x38],rax                  ; ERDP = XK_EVT
    lea rax,[r15+XK_ERST]
    mov [rdx+0x30],rax                  ; ERSTBA
    mov dword [rdx+0x24],0              ; IMOD = 0
    mov dword [rdx+0x20],3              ; IMAN = IE | IP

    ; Start controller (Run/Stop = 1)
    or dword [rbx],1
    lea rdi,[rbx+4]
    mov esi,1
    xor edx,edx
    mov ecx,200
    call xk_mmio_wait
    lea rdi,[k_xk_run]
    test eax,eax
    jnz .ctrl_fail
    lea rdi,[k_xk_ports]
    call xk_say
    mov eax,[r14+XS_MAXPORTS]
    call xk_dec
    ; USB2 devices reappear only after the controller reset plus connect debounce
    ; (100 ms+); scan after 300 ms, then rescan unexamined ports every 250 ms.
    mov ecx,300
    call xk_mdelay

.scan_pass:
    ; Scan all root-hub ports for a HID Boot Keyboard
    mov r12d,1                          ; 1-based port index
.port_lp:
    cmp r12d,[r14+XS_MAXPORTS]
    ja .pass_end
    lea eax,[r12d-1]
    bt [r14+XS_SEEN],rax                ; already examined (not a keyboard)
    jc .port_next
    mov eax,r12d
    dec eax
    shl eax,4
    mov rbx,[r14+XS_OP]
    lea rbx,[rbx+0x400+rax]             ; PORTSC(port)
    mov eax,[rbx]
    test eax,1                          ; CCS = Current Connect Status
    jz .port_next
    ; Reset if not yet enabled (USB2 needs Port Reset; USB3 auto-enables) or if
    ; a previous pass failed after addressing this port (return device to addr 0).
    push rax
    lea eax,[r12d-1]
    btr [r14+XS_NEED_RST],rax
    pop rax
    jc .do_reset
    test eax,2                          ; PED
    jnz .port_ready
.do_reset:
    and eax,XK_PORTSC_KEEP
    or eax,(1<<4)                       ; PR = Port Reset
    mov [rbx],eax
    mov rdi,rbx
    mov esi,(1<<4)
    xor edx,edx
    mov ecx,300
    call xk_mmio_wait
    test eax,eax
    jnz .port_rfail
    mov ecx,20
    call xk_mdelay
    mov eax,[rbx]
    test eax,2                          ; PED?
    jz .port_rfail
.port_ready:
    ; Clear RW1C change bits
    mov ecx,eax
    and ecx,XK_PORTSC_KEEP
    or ecx,XK_PORTSC_CLR
    mov [rbx],ecx
    mov ecx,eax
    shr ecx,10
    and ecx,0x0f                        ; Port Speed (1=FS, 2=LS, 3=HS, 4=SS)
    test ecx,ecx
    jz .port_next
    mov [r14+XS_D_SPEED],ecx
    mov [r14+XS_D_RPORT],r12d
    mov dword [r14+XS_D_ROUTE],0
    mov dword [r14+XS_D_TT],0
    mov dword [r14+XS_D_HPORT],0
    lea rax,[r15+XK_EP0R]
    mov [r14+XS_EP0RING],rax
    lea rax,[r15+XK_DEVCTX]
    mov [r14+XS_DEVCTXP],rax
    call xk_enum
    cmp eax,XE_KBD
    je .found
    cmp eax,XE_HUB
    je .hub
    cmp eax,XE_OTHER
    je .not_kbd
    lea eax,[r12d-1]
    bts [r14+XS_NEED_RST],rax           ; reset port back to Default state before retry
    cmp dword [r14+XS_SCAN],XK_SCAN_PASSES-1
    jb .port_next                       ; report errors on the last pass only
    call xk_port_tag
    call xk_print_err
    jmp .port_next
.hub:
    call xk_port_tag
    lea rdi,[k_xk_hub]
    call xk_say
    call xk_hub_scan                    ; eax = 0: keyboard behind the hub is live
    mov dword [r14+XS_D_HPORT],0
    test eax,eax
    jz .found_nl
    call xk_disable_slot                ; release the hub
    jmp .mark_seen
.not_kbd:
    call xk_port_tag
    mov al,'n'
    call xk_chr
.mark_seen:
    lea eax,[r12d-1]
    bts [r14+XS_SEEN],rax               ; don't re-enumerate it on later passes
    jmp .port_next
.found:
    call xk_port_tag
    mov al,'K'
    call xk_chr
.found_nl:
    call nl
    mov byte [xhci_active],1
    jmp .done
.port_rfail:
    cmp dword [r14+XS_SCAN],XK_SCAN_PASSES-1
    jb .port_next
    call xk_port_tag
    mov al,'r'
    call xk_chr
.port_next:
    inc r12d
    jmp .port_lp

.pass_end:
    inc dword [r14+XS_SCAN]
    cmp dword [r14+XS_SCAN],XK_SCAN_PASSES
    jae .ctrl_halt
    mov ecx,250
    call xk_mdelay
    jmp .scan_pass

.ctrl_halt:
    ; No keyboard on this controller: halt it cleanly before trying next
    lea rdi,[k_xk_nokbd]
    call xk_say
    mov rbx,[r14+XS_OP]
    and dword [rbx],~1
.ctrl_skip:
    inc ebp
    jmp .next_ctrl
.ctrl_fail:                             ; rdi = reason
    call xk_say
    call nl
    jmp .ctrl_skip
.no_dma:
    lea rdi,[k_xk_nodma]
    call xk_say
    jmp .done
.no_ctrl:
    lea rdi,[k_xk_noctl]
    call xk_say
    jmp .done

.done:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; xk_disable_slot: Disable Slot for the current device (XS_SLOT)
; ----------------------------------------------------------------------------
xk_disable_slot:
    push r8
    push r9
    push r10
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(10<<10)                    ; TRB_DISABLE_SLOT
    call xk_cmd
    pop r10
    pop r9
    pop r8
    ret

; xk_swap: exchange the current device record with the parked one (XS_H_*)
xk_swap:
    push rax
    push rdx
%macro XK_XCHG4 2
    mov eax,[r14+%1]
    mov edx,[r14+%2]
    mov [r14+%1],edx
    mov [r14+%2],eax
%endmacro
%macro XK_XCHG8 2
    mov rax,[r14+%1]
    mov rdx,[r14+%2]
    mov [r14+%1],rdx
    mov [r14+%2],rax
%endmacro
    XK_XCHG4 XS_SLOT,XS_H_SLOT
    XK_XCHG4 XS_EP0_IDX,XS_H_IDX
    XK_XCHG4 XS_EP0_CYC,XS_H_CYC
    XK_XCHG8 XS_EP0RING,XS_H_RING
    XK_XCHG8 XS_DEVCTXP,XS_H_CTX
    pop rdx
    pop rax
    ret

; ----------------------------------------------------------------------------
; xk_enum(r14=st, r15=dma): enumerate the device described by XS_D_SPEED/RPORT/
; ROUTE/TT on the current device record (XS_EP0RING / XS_DEVCTXP).
;   XE_KBD   boot keyboard configured, first interrupt transfer armed (slot kept)
;   XE_HUB   hub addressed and configured (slot kept)
;   XE_OTHER something else (slot disabled)
;   XE_ERR   XS_STEP / XS_D_CC say what failed (slot disabled)
; Preserves rbx, rbp, r12, r13.
; ----------------------------------------------------------------------------
xk_enum:
    push rbx
    push rbp
    push r12
    push r13
    mov dword [r14+XS_STEP],XST_SLOT
    xor r8d,r8d
    xor r9d,r9d
    mov r10d,(9<<10)                    ; Enable Slot
    call xk_cmd
    test eax,eax
    jnz .err
    mov eax,[r14+XS_EV_CTL]
    shr eax,24
    test eax,eax
    jz .err
    mov [r14+XS_SLOT],eax

    ; Zero Input Context, Output Device Context and EP0 ring
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    mov rdi,[r14+XS_DEVCTXP]
    mov ecx,4096/8
    rep stosq
    mov rdi,[r14+XS_EP0RING]
    mov ecx,4096/8
    rep stosq
    mov dword [r14+XS_EP0_IDX],0
    mov dword [r14+XS_EP0_CYC],1
    mov eax,[r14+XS_SLOT]
    mov rdx,[r14+XS_DEVCTXP]
    mov [r15+XK_DCBAA+rax*8],rdx

    ; Input Context: A0|A1, Slot Context, EP0 Context
    mov dword [r15+XK_INCTX+4],3
    mov ecx,[r14+XS_CSZ]
    lea rdi,[r15+XK_INCTX+rcx]
    mov ebx,[r14+XS_D_SPEED]
    mov eax,ebx
    shl eax,20
    or eax,(1<<27)                      ; Context Entries = 1
    or eax,[r14+XS_D_ROUTE]
    mov [rdi+0],eax
    mov eax,[r14+XS_D_RPORT]
    shl eax,16                          ; Root Hub Port Number
    mov [rdi+4],eax
    mov eax,[r14+XS_D_TT]               ; TT Hub Slot ID | TT Port Number << 8
    mov [rdi+8],eax
    add rdi,rcx
    mov edx,64                          ; default MPS (HS)
    cmp ebx,1                           ; Full Speed -> start with 8 (xHCI 4.3.2)
    je .mps_8
    cmp ebx,2                           ; Low Speed -> 8
    jne .not_ls
.mps_8:
    mov edx,8
.not_ls:
    cmp ebx,4                           ; SuperSpeed -> 512
    jne .not_ss
    mov edx,512
.not_ss:
    shl edx,16
    or edx,(3<<1)|(4<<3)                ; CErr=3, EPType=Control(4)
    mov [rdi+4],edx
    mov rax,[r14+XS_EP0RING]
    or rax,1                            ; DCS=1
    mov [rdi+8],rax
    mov dword [rdi+16],8                ; Avg TRB Length = 8

    mov dword [r14+XS_STEP],XST_ADDR
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(11<<10)                    ; Address Device
    call xk_cmd
    test eax,eax
    jnz .err_slot
    mov ecx,10
    call xk_mdelay

    ; Device Descriptor (first 8 bytes): bDeviceClass and bMaxPacketSize0
    mov dword [r14+XS_STEP],XST_DEV8
    mov qword [r15+XK_BUF],0
    mov r8,0x0008000001000680           ; GET_DESCRIPTOR(DEVICE, 8)
    mov r9d,8
    mov r10d,1
    call xk_ctrl_xfer
    test eax,eax
    jnz .err_slot
    movzx ebp,byte [r15+XK_BUF+4]       ; bDeviceClass (9 = hub)
    cmp ebx,1                           ; Full Speed: fix EP0 MPS if not 8
    jne .get_cfg_hdr
    movzx eax,byte [r15+XK_BUF+7]       ; bMaxPacketSize0
    cmp eax,16
    je .upd_ep0_mps
    cmp eax,32
    je .upd_ep0_mps
    cmp eax,64
    jne .get_cfg_hdr
.upd_ep0_mps:
    ; Evaluate Context (TRB type 13) with Add Flag A1 to update EP0 MPS
    mov edx,eax
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    mov dword [r15+XK_INCTX+4],2        ; A1 = EP0 only
    mov ecx,[r14+XS_CSZ]
    lea rdi,[r15+XK_INCTX+rcx*2]        ; EP0 Context
    shl edx,16
    or edx,(3<<1)|(4<<3)
    mov [rdi+4],edx
    mov dword [r14+XS_STEP],XST_EVAL
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(13<<10)                    ; Evaluate Context
    call xk_cmd
    test eax,eax
    jnz .err_slot

.get_cfg_hdr:
    ; GET_DESCRIPTOR(CONFIG, 9 bytes first to get wTotalLength)
    lea rdi,[r15+XK_BUF]
    xor eax,eax
    mov ecx,512/8
    rep stosq
    mov dword [r14+XS_STEP],XST_CFG9
    mov r8,0x0009000002000680
    mov r9d,9
    mov r10d,1
    call xk_ctrl_xfer
    test eax,eax
    jnz .err_slot
    movzx r9d,word [r15+XK_BUF+2]       ; wTotalLength
    cmp r9d,9
    jb .err_slot
    cmp r9d,512
    jbe .len_ok
    mov r9d,512
.len_ok:
    mov dword [r14+XS_STEP],XST_CFG
    push r9
    mov r8,0x0000000002000680
    mov rax,r9
    shl rax,48
    or r8,rax
    mov r10d,1
    call xk_ctrl_xfer
    pop r9
    test eax,eax
    jnz .err_slot

    ; Parse: HID Boot Keyboard interface (3/1/1) + its interrupt IN endpoint;
    ; also note a hub interface (class 9)
    lea rsi,[r15+XK_BUF]
    lea rdi,[rsi+r9]
    xor ebx,ebx                         ; bl=in_kbd_iface, bh=bConfigVal
    xor edx,edx                         ; dl=iface_num, dh=ep_addr
    xor ecx,ecx                         ; cx=mps, bits 16..23=interval
.desc_lp:
    lea rax,[rsi+2]
    cmp rax,rdi
    ja .desc_done
    movzx eax,byte [rsi]
    cmp eax,2
    jb .desc_done
    lea r8,[rsi+rax]
    cmp r8,rdi
    ja .desc_done
    movzx r8d,byte [rsi+1]
    cmp r8d,2                           ; Configuration
    jne .d_if
    cmp eax,9
    jb .d_next
    mov bh,[rsi+5]                      ; bConfigurationValue
    jmp .d_next
.d_if:
    cmp r8d,4                           ; Interface
    jne .d_ep
    xor bl,bl
    cmp eax,9
    jb .d_next
    cmp byte [rsi+5],9                  ; Hub
    jne .d_hid
    mov ebp,9
    jmp .d_next
.d_hid:
    cmp byte [rsi+5],3                  ; HID
    jne .d_next
    cmp byte [rsi+6],1                  ; Boot subclass
    jne .d_next
    cmp byte [rsi+7],1                  ; Keyboard protocol
    jne .d_next
    mov bl,1
    mov dl,[rsi+2]                      ; bInterfaceNumber
    jmp .d_next
.d_ep:
    cmp r8d,5                           ; Endpoint
    jne .d_next
    test bl,bl
    jz .d_next
    cmp eax,7
    jb .d_next
    mov r8b,[rsi+3]
    and r8b,3
    cmp r8b,3                           ; Interrupt
    jne .d_next
    test byte [rsi+2],0x80              ; IN
    jz .d_next
    mov dh,[rsi+2]                      ; bEndpointAddress
    movzx ecx,word [rsi+4]
    and ecx,0x7ff                       ; MPS
    movzx eax,byte [rsi+6]
    shl eax,16
    or ecx,eax
    jmp .desc_done
.d_next:
    movzx eax,byte [rsi]
    add rsi,rax
    jmp .desc_lp
.desc_done:
    test dh,dh
    jnz .kbd
    cmp ebp,9
    je .hub
    call xk_disable_slot
    mov eax,XE_OTHER
    jmp .ret

.hub:
    mov dword [r14+XS_STEP],XST_SETCFG
    movzx eax,bh
    shl rax,16
    or rax,0x0000000000000900           ; SET_CONFIGURATION
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer
    test eax,eax
    jnz .err_slot
    mov eax,XE_HUB
    jmp .ret

.kbd:
    push rbx
    push rdx
    push rcx
    mov dword [r14+XS_STEP],XST_SETCFG
    movzx eax,bh
    shl rax,16
    or rax,0x0000000000000900           ; SET_CONFIGURATION(bConfigurationValue)
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer
    test eax,eax
    jnz .pop3_err
    mov rdx,[rsp+8]
    movzx eax,dl
    shl rax,32
    or rax,0x0000000000000b21           ; SET_PROTOCOL(Boot) on the interface
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer                   ; best-effort (some keyboards stall it)
    mov rdx,[rsp+8]
    movzx eax,dl
    shl rax,32
    or rax,0x0000000000000a21           ; SET_IDLE(0)
    mov r8,rax
    xor r9d,r9d
    xor r10d,r10d
    call xk_ctrl_xfer                   ; best-effort
    pop rcx
    pop rdx
    pop rbx

    ; DCI = (ep_num * 2) + 1 (IN endpoint)
    movzx eax,dh
    and eax,0x0f
    jz .err_slot
    shl eax,1
    inc eax
    mov [r14+XS_INT_DCI],eax
    movzx edx,cx
    cmp edx,8
    jae .mps_ok
    mov edx,8
.mps_ok:
    mov [r14+XS_INT_MPS],edx
    mov dword [r14+XS_INT_LEN],8

    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    lea rdi,[r15+XK_INTR]
    mov ecx,4096/8
    rep stosq
    mov dword [r14+XS_INT_IDX],0
    mov dword [r14+XS_INT_CYC],1

    ; Add Flags: A0 (Slot) | (1 << DCI)
    mov ecx,[r14+XS_INT_DCI]
    mov eax,1
    shl eax,cl
    or eax,1
    mov [r15+XK_INCTX+4],eax

    ; Slot Context from the Output Device Context, Context Entries = DCI
    mov r8d,[r14+XS_CSZ]
    mov rsi,[r14+XS_DEVCTXP]
    lea rdi,[r15+XK_INCTX+r8]
    mov eax,[rsi]
    and eax,0x07ffffff
    mov edx,ecx
    shl edx,27
    or eax,edx
    mov [rdi],eax
    mov eax,[rsi+4]
    mov [rdi+4],eax
    mov eax,[rsi+8]
    mov [rdi+8],eax
    mov eax,[rsi+12]
    mov [rdi+12],eax

    ; Interrupt IN Endpoint Context at XK_INCTX + (DCI + 1) * CSZ
    lea eax,[ecx+1]
    imul eax,r8d
    lea rdi,[r15+XK_INCTX+rax]
    mov dword [rdi+0],(6<<16)           ; Interval = 2^6 * 125 us = 8 ms
    mov eax,[r14+XS_INT_MPS]
    shl eax,16
    or eax,(3<<1)|(7<<3)                ; CErr=3, EPType=Interrupt IN (7)
    mov [rdi+4],eax
    lea rax,[r15+XK_INTR]
    or rax,1
    mov [rdi+8],rax
    mov eax,[r14+XS_INT_MPS]
    shl eax,16
    or eax,8
    mov [rdi+16],eax

    mov dword [r14+XS_STEP],XST_CFGEP
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(12<<10)                    ; Configure Endpoint
    call xk_cmd
    test eax,eax
    jnz .err_slot
    call xk_arm_int
    mov eax,XE_KBD
    jmp .ret

.pop3_err:
    add rsp,24
.err_slot:
    mov [r14+XS_D_CC],eax
    call xk_disable_slot
    mov eax,XE_ERR
    jmp .ret
.err:
    mov [r14+XS_D_CC],eax
    mov eax,XE_ERR
.ret:
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; xk_hub_req(r8 = setup qword, r9d = length, r10d = dir_in): control transfer to
; the hub (current record) -> eax = cc (0 ok). Keeps the other registers.
xk_hub_req:
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    call xk_ctrl_xfer
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret

; xk_hub_port_status(r13d = hub port) -> eax = cc, ecx = wPortStatus | wPortChange << 16
xk_hub_port_status:
    mov dword [r15+XK_BUF],0
    mov r8d,r13d
    shl r8,32
    mov rax,0x00040000000000A3          ; GET_STATUS(port), 4 bytes
    or r8,rax
    mov r9d,4
    mov r10d,1
    call xk_hub_req
    mov ecx,[r15+XK_BUF]
    ret

; xk_hub_port_feature(r13d = hub port, edx = feature, eax = 3 set / 1 clear)
xk_hub_port_feature:
    shl eax,8
    or eax,0x23                         ; class, other (port)
    movzx r8d,ax
    mov eax,edx
    shl rax,16
    or r8,rax
    mov eax,r13d
    shl rax,32
    or r8,rax
    xor r9d,r9d
    xor r10d,r10d
    jmp xk_hub_req

; ----------------------------------------------------------------------------
; xk_hub_scan(r12d = root port): the current device record is a configured hub
; on a root port (XS_D_SPEED = its speed). Marks the slot as a hub, powers and
; resets every hub port and enumerates what is attached (one hub tier).
; -> eax = 0 a keyboard behind the hub is configured and is now the current
;    record (the hub stays parked in XS_H_*); 1 none (the hub is current again)
; ----------------------------------------------------------------------------
xk_hub_scan:
    push rbx
    push rbp
    push r12
    push r13
    sub rsp,8
    mov ebp,[r14+XS_D_SPEED]            ; hub speed
    cmp ebp,4
    jae .none                           ; SuperSpeed hub: its USB2 half is a separate port
    mov dword [r14+XS_D_HPORT],0

    ; Hub descriptor: bNbrPorts, wHubCharacteristics (TT think time), bPwrOn2PwrGood
    mov dword [r14+XS_STEP],XST_HUBD
    mov qword [r15+XK_BUF],0
    mov qword [r15+XK_BUF+8],0
    mov r8,0x00090000290006A0           ; GET_DESCRIPTOR(HUB, 9)
    mov r9d,9
    mov r10d,1
    call xk_hub_req
    test eax,eax
    jnz .hub_err
    movzx ebx,byte [r15+XK_BUF+2]       ; bNbrPorts
    test ebx,ebx
    jz .none
    cmp ebx,15                          ; route string tier nibble limit
    jbe .np_ok
    mov ebx,15
.np_ok:
    movzx eax,byte [r15+XK_BUF+5]       ; bPwrOn2PwrGood (2 ms units)
    mov [rsp],eax
    movzx r13d,word [r15+XK_BUF+3]      ; wHubCharacteristics
    shr r13d,5
    and r13d,3                          ; TT think time

    ; Tell the xHC this slot is a hub: Hub=1, Number of Ports, TTT (Configure
    ; Endpoint per xHCI 6.2.2.3; Evaluate Context as fallback for xHCI 0.95)
    lea rdi,[r15+XK_INCTX]
    xor eax,eax
    mov ecx,4096/8
    rep stosq
    mov dword [r15+XK_INCTX+4],1        ; A0
    mov ecx,[r14+XS_CSZ]
    mov rsi,[r14+XS_DEVCTXP]
    lea rdi,[r15+XK_INCTX+rcx]
    mov eax,[rsi]
    or eax,(1<<26)                      ; Hub
    mov [rdi],eax
    mov eax,[rsi+4]
    and eax,0x00ffffff
    mov edx,ebx
    shl edx,24                          ; Number of Ports
    or eax,edx
    mov [rdi+4],eax
    mov eax,[rsi+8]
    cmp ebp,3
    jne .no_ttt
    and eax,~(3<<16)
    mov edx,r13d
    shl edx,16                          ; TT Think Time (HS hubs)
    or eax,edx
.no_ttt:
    mov [rdi+8],eax
    mov eax,[rsi+12]
    mov [rdi+12],eax
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(12<<10)                    ; Configure Endpoint
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    call xk_cmd
    test eax,eax
    jz .hub_marked
    mov r10d,[r14+XS_SLOT]
    shl r10d,24
    or r10d,(13<<10)                    ; Evaluate Context (xHCI 0.95 fallback)
    lea r8,[r15+XK_INCTX]
    xor r9d,r9d
    call xk_cmd                         ; best-effort
.hub_marked:

    ; Power every port, then wait PwrOn2PwrGood + connect debounce
    mov r13d,1
.pwr_lp:
    mov edx,8                           ; PORT_POWER
    mov eax,3
    call xk_hub_port_feature
    inc r13d
    cmp r13d,ebx
    jbe .pwr_lp
    mov ecx,[rsp]
    shl ecx,1
    cmp ecx,100
    jae .pg_ok
    mov ecx,100
.pg_ok:
    add ecx,200
    call xk_mdelay

    mov r13d,1
.hp_lp:
    mov [r14+XS_D_HPORT],r13d
    mov dword [r14+XS_STEP],XST_HSTAT
    call xk_hub_port_status
    test eax,eax
    jnz .hp_err
    test ecx,1                          ; PORT_CONNECTION
    jz .hp_next
    mov edx,4                           ; PORT_RESET
    mov eax,3
    call xk_hub_port_feature
    mov r12d,50                         ; up to 500 ms
.rst_wait:
    mov ecx,10
    call xk_mdelay
    call xk_hub_port_status
    test eax,eax
    jnz .hp_err
    test ecx,(1<<4)                     ; PORT_RESET still set
    jnz .rst_more
    test ecx,(1<<1)                     ; PORT_ENABLE
    jnz .rst_done
.rst_more:
    dec r12d
    jnz .rst_wait
    mov r12d,[r14+XS_D_RPORT]
    call xk_port_tag
    mov al,'r'
    call xk_chr
    jmp .hp_next
.rst_done:
    push rcx
    mov edx,20                          ; C_PORT_RESET
    mov eax,1
    call xk_hub_port_feature
    mov edx,16                          ; C_PORT_CONNECTION
    mov eax,1
    call xk_hub_port_feature
    mov ecx,20                          ; reset recovery
    call xk_mdelay
    pop rcx
    mov eax,2                           ; Low Speed
    test ecx,(1<<9)
    jnz .spd
    mov eax,3                           ; High Speed
    test ecx,(1<<10)
    jnz .spd
    mov eax,1                           ; Full Speed
.spd:
    ; Park the hub, enumerate the device on a fresh record
    mov edx,[r14+XS_SLOT]               ; hub slot (for the TT)
    mov dword [r14+XS_H_SLOT],0
    mov dword [r14+XS_H_IDX],0
    mov dword [r14+XS_H_CYC],1
    lea rsi,[r15+XK_EP0R2]
    mov [r14+XS_H_RING],rsi
    lea rsi,[r15+XK_DEVCTX2]
    mov [r14+XS_H_CTX],rsi
    call xk_swap
    mov [r14+XS_D_SPEED],eax
    mov dword [r14+XS_D_TT],0
    cmp ebp,3                           ; LS/FS device behind a HS hub: route via its TT
    jne .no_tt
    cmp eax,2
    ja .no_tt
    mov eax,r13d
    shl eax,8
    or eax,edx
    mov [r14+XS_D_TT],eax
.no_tt:
    mov [r14+XS_D_ROUTE],r13d           ; tier-1 route string = hub port
    call xk_enum
    mov r12d,[r14+XS_D_RPORT]
    cmp eax,XE_KBD
    je .kbd
    cmp eax,XE_HUB
    jne .child_done
    ; Unhandled nested hub (tier > 1): disable its slot before swapping back
    ; so its slot and XK_DEVCTX2/XK_EP0R2 are not leaked or reused live.
    call xk_disable_slot
    mov eax,XE_OTHER
.child_done:
    call xk_swap                        ; the hub is current again
    ; Disable the rejected/failed downstream hub port (CLEAR_FEATURE PORT_ENABLE)
    ; so it stops responding if the xHC reuses its freed USB address on a sibling.
    push rax
    mov edx,1                           ; PORT_ENABLE
    mov eax,1                           ; CLEAR_FEATURE
    call xk_hub_port_feature
    pop rax
    call xk_port_tag
    cmp eax,XE_OTHER
    jne .child_err
    mov al,'n'
    call xk_chr
    jmp .hp_next
.child_err:
    call xk_print_err
    jmp .hp_next
.hp_err:
    mov [r14+XS_D_CC],eax
    mov r12d,[r14+XS_D_RPORT]
    call xk_port_tag
    call xk_print_err
.hp_next:
    inc r13d
    cmp r13d,ebx
    jbe .hp_lp
.none:
    mov eax,1
    jmp .out
.kbd:
    call xk_port_tag
    mov al,'K'
    call xk_chr
    xor eax,eax
    jmp .out
.hub_err:
    mov [r14+XS_D_CC],eax
    mov r12d,[r14+XS_D_RPORT]
    call xk_port_tag
    call xk_print_err
    jmp .none
.out:
    add rsp,8
    pop r13
    pop r12
    pop rbp
    pop rbx
    ret

; ----------------------------------------------------------------------------
; xhci_kbd_poll() -> polls active xHCI event ring & returns next key in al (0=none)
; ----------------------------------------------------------------------------
xhci_kbd_poll:
    cmp byte [xhci_active],0
    je .none
    push rbx
    push rcx
    push rdx
    push rsi
    push rdi
    push r14
    push r15

    mov r15,[xhci_dma_pa]
    lea r14,[r15+XK_ST]

    ; Drain any pending events from Event Ring
.drain:
    call xk_evt_pop
    test eax,eax
    jz .pop_key
    mov eax,[r14+XS_EV_CTL]
    shr eax,10
    and eax,0x3f
    cmp eax,32                          ; TRB_XFER_EVT
    jne .drain
    ; Check completion code (1=Success or 13=Short Packet)
    mov eax,[r14+XS_EV_STS]
    shr eax,24
    cmp eax,1
    je .got_rpt
    cmp eax,13
    jne .rearm
.got_rpt:
    ; Decode 8-byte HID Boot Keyboard Report at [r15+XK_RPT_OFF]
    lea rsi,[r15+XK_RPT_OFF]
    mov al,[rsi]                        ; modifier byte (bit 1/5=Shift, bit 0/4=Ctrl)
    mov [xhci_mods],al
    ; Check each of the 6 keycode slots [rsi+2..rsi+7] against xhci_prev_rep[2..7]
    mov ecx,2
.k_lp:
    cmp ecx,8
    jae .save_prev
    movzx eax,byte [rsi+rcx]
    cmp al,4                            ; 0=none, 1=rollover, 2=POSTfail, 3=undef
    jb .k_nxt
    ; Was this usage already pressed in previous report?
    lea rdi,[xhci_prev_rep+2]
    mov edx,6
.chk_prev:
    cmp al,[rdi]
    je .k_nxt
    inc rdi
    dec edx
    jnz .chk_prev
    ; Newly pressed HID usage in al -> translate & push into xhci_kbuf!
    call xk_hid_to_key
    test al,al
    jz .k_nxt
    mov edx,[xhci_kbuf_head]
    mov ebx,edx
    inc ebx
    and ebx,63
    cmp ebx,[xhci_kbuf_tail]
    je .k_nxt
    lea rdi,[xhci_kbuf]
    mov [rdi+rdx],al
    mov [xhci_kbuf_head],ebx
.k_nxt:
    inc ecx
    jmp .k_lp
.save_prev:
    mov rax,[rsi]
    mov [xhci_prev_rep],rax
.rearm:
    call xk_arm_int
    jmp .drain

.pop_key:
    mov edx,[xhci_kbuf_tail]
    cmp edx,[xhci_kbuf_head]
    je .ret0
    lea rdi,[xhci_kbuf]
    movzx eax,byte [rdi+rdx]
    inc edx
    and edx,63
    mov [xhci_kbuf_tail],edx
    jmp .out
.ret0:
    xor eax,eax
.out:
    pop r15
    pop r14
    pop rdi
    pop rsi
    pop rdx
    pop rcx
    pop rbx
    ret
.none:
    xor eax,eax
    ret

; Translate USB HID Boot Keyboard usage (al) + [xhci_mods] -> ASCII or virtual keycode
xk_hid_to_key:
    push rbx
    movzx ebx,al
    ; Special keys first
    cmp bl,0x28                         ; Enter
    je .k_ent
    cmp bl,0x29                         ; Esc
    je .k_esc
    cmp bl,0x2a                         ; Backspace
    je .k_bs
    cmp bl,0x2b                         ; Tab
    je .k_tab
    cmp bl,0x3a                         ; F1
    je .k_f1
    cmp bl,0x3b                         ; F2
    je .k_f2
    cmp bl,0x3c                         ; F3
    je .k_f3
    cmp bl,0x4f                         ; Right Arrow
    je .k_rt
    cmp bl,0x50                         ; Left Arrow
    je .k_lt
    cmp bl,0x51                         ; Down Arrow
    je .k_dn
    cmp bl,0x52                         ; Up Arrow
    je .k_up
    ; Ctrl+W (HID 0x1a = 'w')
    test byte [xhci_mods],0x11          ; LCtrl or RCtrl
    jz .printable
    cmp bl,0x1a
    je .k_ctrl_w
    cmp bl,0x06                         ; Ctrl+C -> Esc
    je .k_esc
.printable:
    cmp bl,0x38                         ; max table entry ('/')
    ja .k_none
    lea rax,[xk_hid_lo]
    test byte [xhci_mods],0x22          ; LShift or RShift
    jz .lu
    lea rax,[xk_hid_hi]
.lu:
    movzx eax,byte [rax+rbx]
    pop rbx
    ret
.k_ent:    mov eax,13
           pop rbx
           ret
.k_esc:    mov eax,27
           pop rbx
           ret
.k_bs:     mov eax,8
           pop rbx
           ret
.k_tab:    mov eax,9
           pop rbx
           ret
.k_ctrl_w: mov eax,23
           pop rbx
           ret
.k_up:     mov eax,0x81
           pop rbx
           ret
.k_dn:     mov eax,0x82
           pop rbx
           ret
.k_lt:     mov eax,0x83
           pop rbx
           ret
.k_rt:     mov eax,0x84
           pop rbx
           ret
.k_f1:     mov eax,0x91
           pop rbx
           ret
.k_f2:     mov eax,0x92
           pop rbx
           ret
.k_f3:     mov eax,0x93
           pop rbx
           ret
.k_none:   xor eax,eax
           pop rbx
           ret

; USB HID Usage Page 0x07 tables (indices 0x00..0x38)
xk_hid_lo:
    db 0,0,0,0
    db 'a','b','c','d','e','f','g','h','i','j','k','l','m'
    db 'n','o','p','q','r','s','t','u','v','w','x','y','z'
    db '1','2','3','4','5','6','7','8','9','0'
    db 13,27,8,9,' ','-','=','[',']','\',0,';',39,'`',',','.','/'
xk_hid_hi:
    db 0,0,0,0
    db 'A','B','C','D','E','F','G','H','I','J','K','L','M'
    db 'N','O','P','Q','R','S','T','U','V','W','X','Y','Z'
    db '!','@','#','$','%','^','&','*','(',')'
    db 13,27,8,9,' ','_','+','{','}','|',0,':',34,'~','<','>','?'
