#!/bin/sh
set -e
BURST_DIR="$1"
TARGET_NAME="$2"
SAVE_DNG="$3"
DNG=$(ls "$BURST_DIR"/*.dng 2>/dev/null | sort -V | tail -n 1)
[ -n "$DNG" ] || DNG="$BURST_DIR/1.dng"
if [ -f "$DNG" ] && command -v exiftool >/dev/null 2>&1; then
	exiftool -q -overwrite_original \
		-CalibrationIlluminant1#=17 -CalibrationIlluminant2#=21 \
		-BlackLevel="16" \
		-ColorMatrix1="1.3277 -0.5079 -0.0867 0.2404 0.6299 0.1301 0.1352 0.0532 0.2614" \
		-ColorMatrix2="1.1672 -0.3848 -0.0596 -0.0312 0.8057 0.2057 0.0695 0.0503 0.3213" \
		-ProfileToneCurve="0 0 0.12 0.08 0.50 0.58 0.85 0.90 1 1" \
		"$DNG" || true
fi
if command -v postprocess-single >/dev/null 2>&1; then
	postprocess-single "$DNG" "$TARGET_NAME.jpg" 0 >/dev/null
	if [ "$SAVE_DNG" -eq 1 ] 2>/dev/null && [ -f "$DNG" ]; then
		cp "$DNG" "$TARGET_NAME.dng"
	fi
	rm -rf "$BURST_DIR"
	echo "$TARGET_NAME.jpg"
else
	exec /usr/share/megapixels/postprocess.sh "$BURST_DIR" "$TARGET_NAME" "$SAVE_DNG"
fi
