#!/bin/bash
# Boot a throwaway UEFI test VM with the gpu-mux ISO on a passthrough GPU
# and run a serial probe against it. Environment overrides:
#   HYPER simple placeholders: VMID, GPU_BDF, ISO (template path), PROBE (python file), PROBE_LOG
set -x
VMID="${VMID:-106}"
GPU_BDF="${GPU_BDF:-<gpu-bdf>}"
ISO="${ISO:-local:iso/gpumux-full.iso}"
PROBE="${PROBE:-/root/probe_serial_prompt.py}"
pkill -9 -f m4full_capture 2>/dev/null; pkill -9 -f probe_ 2>/dev/null; sleep 1
for d in /proc/[0-9]*; do tr "\0" " " < $d/cmdline 2>/dev/null | grep -q "gpumux-m[4]" && kill -9 ${d#/proc/} 2>/dev/null; done
sleep 2
qm destroy $VMID --purge 2>/dev/null; sleep 2
echo 1 > /sys/bus/pci/rescan; sleep 2
qm create $VMID --name gpumux-m4 --machine q35 --bios ovmf --cpu host --cores 4 --memory 16384 --vga std --net0 e1000,bridge=vmbr0 --hostpci0 $GPU_BDF,rombar=1 --efidisk0 local:0,efitype=4m,format=raw --serial0 socket
qm set $VMID --ide2 $ISO,media=cdrom
qm set $VMID --boot order=ide2
rm -f /root/serial_smoke.log /root/probe_run.log
setsid python3 $PROBE /run/qemu-server/$VMID.serial0 "${PROMPT:-The capital of France is}" "${EXPECT:-Paris}" /root/serial_smoke.log > /root/probe_run.log 2>&1 < /dev/null &
sleep 2
qm start $VMID
echo BOOTED_OK
