#!/bin/busybox ash
# shellcheck disable=SC1091
# Distro-agnostic Stage 2 initramfs for Realme U1 (MT6771 / RMX1831).
# Decouples boot/kernel/modules/firmware from any Linux rootfs:
#  - Reads /boot.cfg from the persistent 1 MiB 'system' partition (rmx1831_bootcfg)
#  - Supports raw rootfs on userdata, nested GPT inside userdata, SD card, or .img files
#  - Bind-mounts shared kernel modules, firmware, and device helpers from 'recovery' (rmx1831_kmods)
#  - Auto-detects OpenRC (/sbin/init) and systemd (/lib/systemd/systemd, /usr/lib/systemd/systemd)

. /init_functions.sh
. /init_functions_2nd.sh

trap 'halt -f' USR1
trap 'poweroff -f' USR2
trap 'reboot -f' TERM

setup_udev

setup_usb_network
start_unudhcpd

if [ "$nosplash" != "y" ] && [ "$IN_CI" = "false" ]; then
	setup_framebuffer
	splash_start
	splash_set_message "Loading"
fi

setup_dynamic_partitions "${deviceinfo_super_partitions:=}"

run_hooks /hooks

if [ "$debug_shell" = "y" ]; then
	debug_shell
fi

# Read persistent boot.cfg from system partition (rmx1831_bootcfg / mmcblk0p40)
CFG_ROOT="auto"
CFG_ALT_ROOT="auto"
CFG_ROOTFSOPTS="rw,noatime"
CFG_INIT=""
CFG_BIND_KMODS="1"

read_boot_cfg() {
	local cfgdev=""
	cfgdev="$(blkid --label rmx1831_bootcfg 2>/dev/null | head -n1)"
	[ -z "$cfgdev" ] && [ -e /dev/disk/by-partlabel/system ] && cfgdev="/dev/disk/by-partlabel/system"
	[ -z "$cfgdev" ] && [ -e /dev/mmcblk0p40 ] && cfgdev="/dev/mmcblk0p40"
	[ -z "$cfgdev" ] && return 0

	local fstype
	fstype="$(blkid -s TYPE -o value "$cfgdev" 2>/dev/null)"
	[ -z "$fstype" ] && return 0

	mkdir -p /bootcfg
	if mount -t "$fstype" -o ro "$cfgdev" /bootcfg 2>/dev/null; then
		if [ -r /bootcfg/boot.cfg ]; then
			while IFS= read -r line || [ -n "$line" ]; do
				line="${line%$(printf '\r')}"
				case "$line" in
					""|\#*) continue ;;
				esac
				key="${line%%=*}"
				val="${line#*=}"
				case "$key" in
					root) CFG_ROOT="$val" ;;
					alt_root) CFG_ALT_ROOT="$val" ;;
					rootfsopts) [ -n "$val" ] && CFG_ROOTFSOPTS="$val" ;;
					init) CFG_INIT="$val" ;;
					bind_kmods) [ -n "$val" ] && CFG_BIND_KMODS="$val" ;;
				esac
			done < /bootcfg/boot.cfg
		fi
		umount /bootcfg 2>/dev/null || true
	fi
	rmdir /bootcfg 2>/dev/null || true
}

# Parse optional rmx_root= or rmx_init= kernel cmdline override
CMD_ROOT=""
CMD_INIT=""
for word in $(cat /proc/cmdline 2>/dev/null); do
	case "$word" in
		rmx_root=*) CMD_ROOT="${word#rmx_root=}" ;;
		rmx_init=*) CMD_INIT="${word#rmx_init=}" ;;
	esac
done

read_boot_cfg

SELECTED_ROOT="$CFG_ROOT"
# Allow Volume Up during early Stage 2 to switch to alt_root (when explicitly configured)
if [ -n "$CFG_ALT_ROOT" ] && [ "$CFG_ALT_ROOT" != "auto" ] && [ "$CFG_ALT_ROOT" != "$CFG_ROOT" ]; then
	if iskey KEY_VOLUMEUP 2>/dev/null; then
		echo "$LOG_PREFIX Volume Up pressed: switching to alt_root=$CFG_ALT_ROOT"
		beebzzr -b 1 -d 80 &
		SELECTED_ROOT="$CFG_ALT_ROOT"
	fi
else
	check_keys
fi

[ -n "$CMD_ROOT" ] && SELECTED_ROOT="$CMD_ROOT"
[ -n "$CMD_INIT" ] && CFG_INIT="$CMD_INIT"

# Attach loop partitions inside userdata ONLY if userdata has a partition table (not a raw filesystem)
setup_userdata_loop() {
	local udev=""
	[ -e /dev/disk/by-partlabel/userdata ] && udev="/dev/disk/by-partlabel/userdata"
	[ -z "$udev" ] && [ -e /dev/mmcblk0p41 ] && udev="/dev/mmcblk0p41"
	[ -z "$udev" ] && return 0

	local fstype
	fstype="$(blkid -s TYPE -o value "$udev" 2>/dev/null)"
	if [ -n "$fstype" ]; then
		return 0
	fi

	modprobe loop 2>/dev/null || true
	SUBPARTITION_DEV="$udev"
	SUBPARTITION_LOOP="$(losetup --show -Pf --direct-io=on "$udev" 2>/dev/null)" || SUBPARTITION_LOOP=""
	udevadm settle 2>/dev/null || sleep 0.2
}

has_valid_init() {
	local mnt="$1"
	[ -e "$mnt/sbin/init" ] || [ -L "$mnt/sbin/init" ] || \
	[ -e "$mnt/lib/systemd/systemd" ] || [ -L "$mnt/lib/systemd/systemd" ] || \
	[ -e "$mnt/usr/lib/systemd/systemd" ] || [ -L "$mnt/usr/lib/systemd/systemd" ]
}

resolve_spec_dev() {
	local spec="$1"
	local dev=""
	case "$spec" in
		LABEL=*)
			dev="$(blkid --label "${spec#LABEL=}" 2>/dev/null | head -n1)"
			;;
		UUID=*)
			dev="$(blkid --uuid "${spec#UUID=}" 2>/dev/null | head -n1)"
			;;
		PARTLABEL=*)
			dev="/dev/disk/by-partlabel/${spec#PARTLABEL=}"
			[ -e "$dev" ] || dev=""
			;;
		/dev/*)
			[ -e "$spec" ] && dev="$spec"
			;;
	esac
	echo "$dev"
}

mount_block_root() {
	local dev="$1"
	local opts="$2"
	local fstype
	fstype="$(get_partition_type "$dev")"
	case "$fstype" in
		ext2|ext3|ext4|f2fs|btrfs|xfs) ;;
		*)
			echo "$LOG_PREFIX ERROR: Unsupported filesystem '$fstype' on $dev"
			return 1
			;;
	esac
	modprobe "$fstype" 2>/dev/null || true
	check_filesystem "$dev"
	[ "$fstype" = "btrfs" ] && btrfs device scan 2>/dev/null || true
	mount -t "$fstype" -o "$opts" "$dev" /sysroot || return 1
	PMOS_ROOT="$dev"
	return 0
}

try_mount_root() {
	local spec="$1"
	local opts="$CFG_ROOTFSOPTS"

	if [ "$spec" = "auto" ] || [ -z "$spec" ]; then
		# 1. Raw filesystem directly on userdata (e.g. after fastboot flash userdata distro.img)
		local udev=""
		[ -e /dev/disk/by-partlabel/userdata ] && udev="/dev/disk/by-partlabel/userdata"
		[ -z "$udev" ] && [ -e /dev/mmcblk0p41 ] && udev="/dev/mmcblk0p41"
		if [ -n "$udev" ] && [ -n "$(blkid -s TYPE -o value "$udev" 2>/dev/null)" ]; then
			if mount_block_root "$udev" "$opts"; then
				if has_valid_init /sysroot; then
					return 0
				fi
				umount /sysroot 2>/dev/null || true
			fi
		fi

		# 2. Labeled Linux root partitions (inside userdata loop or SD card)
		for lbl in pmOS_root linux_root debian_root arch_root ubuntu_root rootfs; do
			local ldev
			ldev="$(blkid --label "$lbl" 2>/dev/null | head -n1)"
			if [ -n "$ldev" ] && mount_block_root "$ldev" "$opts"; then
				return 0
			fi
		done
		return 1
	fi

	case "$spec" in
		img:*:*)
			local rest host_spec img_rel host_dev host_type loop_dev
			rest="${spec#img:}"
			host_spec="${rest%%:*}"
			img_rel="${rest#*:}"
			host_dev="$(resolve_spec_dev "$host_spec")"
			[ -n "$host_dev" ] || return 1
			host_type="$(get_partition_type "$host_dev")"
			[ -n "$host_type" ] || return 1
			modprobe "$host_type" 2>/dev/null || true
			modprobe loop 2>/dev/null || true
			check_filesystem "$host_dev"
			mkdir -p /img_host
			mount -t "$host_type" -o rw,noatime "$host_dev" /img_host || return 1
			if [ ! -f "/img_host/$img_rel" ]; then
				umount /img_host 2>/dev/null || true
				return 1
			fi
			loop_dev="$(losetup --show -f "/img_host/$img_rel" 2>/dev/null)" || {
				umount /img_host 2>/dev/null || true
				return 1
			}
			if ! mount_block_root "$loop_dev" "$opts"; then
				losetup -d "$loop_dev" 2>/dev/null || true
				umount /img_host 2>/dev/null || true
				return 1
			fi
			mkdir -p /sysroot/.host
			mount --move /img_host /sysroot/.host 2>/dev/null || true
			return 0
			;;
		*)
			local tdev
			tdev="$(resolve_spec_dev "$spec")"
			[ -n "$tdev" ] || return 1
			mount_block_root "$tdev" "$opts"
			return $?
			;;
	esac
}

setup_userdata_loop
run_hooks /hooks-extra

# Retry up to 10s so external SD card (mmcblk1) or loop nodes have time to settle
splash_set_message "Mounting root"
mounted=0
for _ in $(seq 1 20); do
	if try_mount_root "$SELECTED_ROOT"; then
		mounted=1
		break
	fi
	sleep 0.5
	udevadm settle 2>/dev/null || true
done

# If primary configured target failed, try 'auto' fallback once
if [ "$mounted" -eq 0 ] && [ "$SELECTED_ROOT" != "auto" ]; then
	echo "$LOG_PREFIX WARNING: Failed to mount '$SELECTED_ROOT', trying auto fallback"
	if try_mount_root "auto"; then
		mounted=1
	fi
fi

if [ "$mounted" -eq 0 ]; then
	echo "$LOG_PREFIX ERROR: Rootfs '$SELECTED_ROOT' not found!"
	splash_set_error "Rootfs '$SELECTED_ROOT' not found!\nConnect USB (172.16.42.1)"
	fail_halt_boot
fi

# Handle pmOS stowaway layout if present
if [ -e /sysroot/.stowaways/pmos/usr/lib/os-release ]; then
	umount /sysroot
	mkdir -p /stowaway
	mount -o "$CFG_ROOTFSOPTS" "$PMOS_ROOT" /stowaway
	mount --bind /stowaway/.stowaways/pmos /sysroot
fi

# Detect postmarketOS vs generic distro
IS_PMOS=0
if [ -r /sysroot/etc/os-release ] && grep -qE '^ID="?postmarketos"?' /sysroot/etc/os-release; then
	IS_PMOS=1
fi

if [ "$IS_PMOS" -eq 1 ]; then
	# Ensure /boot is mounted inside pmOS if fstab is empty
	if [ ! -s /sysroot/etc/fstab ] || [ -z "$(grep -v '#' /sysroot/etc/fstab | tr -d '[:space:]')" ]; then
		PMOS_BOOT="$(blkid --label pmOS_boot 2>/dev/null | head -n1)"
		if [ -n "$PMOS_BOOT" ]; then
			btype="$(get_partition_type "$PMOS_BOOT")"
			mkdir -p /sysroot/boot
			mount -t "$btype" -o rw "$PMOS_BOOT" /sysroot/boot 2>/dev/null || true
		fi
	fi
fi

# Bind shared kernel modules, firmware, and device helpers from 'recovery' (rmx1831_kmods)
bind_shared_kmods() {
	[ "$CFG_BIND_KMODS" = "0" ] && return 0
	local kdev=""
	kdev="$(blkid --label rmx1831_kmods 2>/dev/null | head -n1)"
	[ -z "$kdev" ] && [ -e /dev/disk/by-partlabel/recovery ] && kdev="/dev/disk/by-partlabel/recovery"
	[ -z "$kdev" ] && [ -e /dev/mmcblk0p2 ] && kdev="/dev/mmcblk0p2"
	[ -z "$kdev" ] && return 0

	local ktype
	ktype="$(blkid -s TYPE -o value "$kdev" 2>/dev/null)"
	[ -n "$ktype" ] || return 0
	modprobe "$ktype" 2>/dev/null || true

	mkdir -p /kmods
	mount -t "$ktype" -o ro "$kdev" /kmods || return 0

	local kver lib_base
	kver="$(uname -r)"
	if [ -L /sysroot/lib ] && [ -d /sysroot/usr ]; then
		lib_base="/sysroot/usr/lib"
	else
		lib_base="/sysroot/lib"
	fi

	# Bind modules if missing/mismatched in rootfs (avoids masking rw rootfs during apk upgrades), or if forced
	if [ -d "/kmods/modules/$kver" ]; then
		if [ "$CFG_BIND_KMODS" = "force" ] || [ ! -f "$lib_base/modules/$kver/modules.dep" ]; then
			mkdir -p "$lib_base/modules/$kver"
			mount --bind "/kmods/modules/$kver" "$lib_base/modules/$kver" 2>/dev/null || true
		fi
	fi
	if [ -d "/kmods/firmware" ]; then
		if [ "$CFG_BIND_KMODS" = "force" ] || [ ! -f "$lib_base/firmware/WIFI_RAM_CODE_6759" ]; then
			mkdir -p "$lib_base/firmware"
			mount --bind "/kmods/firmware" "$lib_base/firmware" 2>/dev/null || true
		fi
	fi
	if [ -f "/kmods/share/rmx1831/wifi.cfg" ] && [ ! -e "/sysroot/data/misc/wifi/wifi.cfg" ]; then
		mkdir -p /sysroot/data/misc/wifi
		cp -f /kmods/share/rmx1831/wifi.cfg /sysroot/data/misc/wifi/wifi.cfg 2>/dev/null || true
	fi
	if [ -d "/kmods/share/rmx1831" ]; then
		mkdir -p /sysroot/opt/rmx1831
		mount --bind /kmods/share/rmx1831 /sysroot/opt/rmx1831 2>/dev/null || true
	fi

	umount /kmods 2>/dev/null || true
	rmdir /kmods 2>/dev/null || true
}

bind_shared_kmods

# Auto-detect init binary if not explicitly pinned in boot.cfg
init=""
for cand in "$CFG_INIT" /sbin/init /lib/systemd/systemd /usr/lib/systemd/systemd /bin/sh; do
	[ -n "$cand" ] || continue
	if [ -e "/sysroot$cand" ] || [ -L "/sysroot$cand" ]; then
		init="$cand"
		break
	fi
done

if [ -z "$init" ]; then
	echo "$LOG_PREFIX ERROR: No init binary found in /sysroot!"
	splash_set_error "No /sbin/init or systemd found!"
	fail_halt_boot
fi

run_hooks /hooks-cleanup

echo "Switching root to $PMOS_ROOT (init=$init)"

if [ -e "/proc/1/fd/3" ]; then
	exec 1>&3 2>&4
elif [ "$debug_shell" != "y" ]; then
	echo "$LOG_PREFIX Disabling console output again (use 'pmos.debug-shell' to keep it enabled)"
	exec >/dev/null 2>&1
fi

if [ "$IS_PMOS" -eq 1 ]; then
	splash_set_message "Starting"
else
	splash_stop
fi

echo ratelimit > /proc/sys/kernel/printk_devkmsg

if [ "$IN_CI" != "true" ]; then
	beebzzr &
fi

killall udevd syslogd unudhcpd 2>/dev/null

for pid in $(pidof sh); do
	if ! [ "$pid" = "1" ]; then
		kill -9 "$pid"
	fi
done

rm /dev/log 2>/dev/null || true

# shellcheck disable=SC2093
exec switch_root /sysroot "$init"

echo "$LOG_PREFIX ERROR: switch_root failed!" > /dev/kmsg
fail_halt_boot
