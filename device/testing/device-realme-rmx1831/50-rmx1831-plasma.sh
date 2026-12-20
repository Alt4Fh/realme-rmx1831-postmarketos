# Trim unneeded background autostart daemons on 2.5 GiB Realme U1 and halve KDE animation duration
if [ -n "$HOME" ] && [ -w "$HOME" ] && [ "$(id -u)" -ge 1000 ]; then
	_cfg="${XDG_CONFIG_HOME:-$HOME/.config}"
	_auto="$_cfg/autostart"
	_stamp="$_cfg/.rmx1831-plasma-tuned"
	if [ ! -e "$_stamp" ]; then
		mkdir -p "$_auto"
		for _d in \
			org.gnome.Evolution-alarm-notify.desktop \
			org.kde.xwaylandvideobridge.desktop \
			xembedsniproxy.desktop \
			gmenudbusmenuproxy.desktop \
			org.kop316.vvmplayer-daemon.desktop \
			vvmd.desktop; do
			if [ -e "/etc/xdg/autostart/$_d" ] && [ ! -e "$_auto/$_d" ]; then
				printf '[Desktop Entry]\nHidden=true\n' > "$_auto/$_d"
			fi
		done
		if command -v kwriteconfig6 >/dev/null 2>&1; then
			kwriteconfig6 --file kdeglobals --group KDE --key AnimationDurationFactor 0.5 2>/dev/null || true
		fi
		touch "$_stamp" 2>/dev/null || true
	fi
	unset _cfg _auto _stamp _d
fi
