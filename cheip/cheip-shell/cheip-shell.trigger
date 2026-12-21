#!/bin/sh
# Runs after every apk transaction that changed /boot, once all packages are
# in: a kernel installed after cheip-shell in the same transaction rewrote
# extlinux.conf with "fdtdir" after our post-upgrade had run (0.4.93 by hand)
[ -x /usr/libexec/cheip/cheip-bootfix ] && /usr/libexec/cheip/cheip-bootfix >/dev/null 2>&1
exit 0
