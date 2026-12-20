#!/bin/sh
set -eu
# Bootstrap MediaTek CONSYS Wi-Fi/BT, ALSA UCM2, udev rules, and GPU/APU helpers
# on any systemd-based Linux rootfs (Debian, Ubuntu, Arch, Fedora) using /opt/rmx1831.

SRC="/opt/rmx1831"
[ -d "$SRC" ] || { echo "ERROR: $SRC not mounted (boot with bind_kmods=1)" >&2; exit 1; }

mkdir -p /data/misc/wifi /etc/udev/rules.d /usr/local/bin
[ -f "$SRC/wifi.cfg" ] && cp -f "$SRC/wifi.cfg" /data/misc/wifi/wifi.cfg && chmod 0644 /data/misc/wifi/wifi.cfg
for r in "$SRC"/9*-realme-rmx1831-*.rules; do
	[ -e "$r" ] && cp -f "$r" /etc/udev/rules.d/
done
for b in wmt_loader gpu-boost mtk-apu-ctl rmx1831-bootcfg; do
	[ -x "$SRC/$b" ] && cp -f "$SRC/$b" "/usr/local/bin/$b" && chmod 0755 "/usr/local/bin/$b"
done
if [ -d "$SRC/ucm2-mt6771" ] && [ -d /usr/share/alsa/ucm2 ]; then
	mkdir -p /usr/share/alsa/ucm2/MediaTek/mt6771/mt6771_mt6358_tfa9890
	cp -a "$SRC/ucm2-mt6771/." /usr/share/alsa/ucm2/MediaTek/mt6771/
fi

if [ -d /etc/systemd/system ]; then
	cat <<'EOF' > /etc/systemd/system/rmx1831-consys.service
[Unit]
Description=MediaTek MT6771 CONSYS Wi-Fi/BT Loader
DefaultDependencies=no
Before=network-pre.target NetworkManager.service wpa_supplicant.service bluetooth.service
After=local-fs.target systemd-udev-settle.service

[Service]
Type=forking
ExecStartPre=/sbin/modprobe mtk_btif
ExecStartPre=/sbin/modprobe wmt_drv
ExecStartPre=/sbin/modprobe wmt_chrdev_wifi
ExecStartPre=/sbin/modprobe wlan_drv_gen3
ExecStart=/usr/local/bin/wmt_loader --daemon --wifi
ExecStartPost=-/sbin/modprobe mtk_bt_hci
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
	systemctl enable rmx1831-consys.service 2>/dev/null || true
fi

echo "Configured Realme U1 CONSYS/udev/UCM2 helpers on this distro."
