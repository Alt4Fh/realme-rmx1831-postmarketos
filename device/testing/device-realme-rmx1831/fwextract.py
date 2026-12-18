#!/usr/bin/python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Cut the MT6755 GPS-core firmware out of the vendor's libmnl.so (like b43-fwcutter: nothing
proprietary is redistributed; the image is taken from the device's own vendor partition).

usage: fwextract.py [path/to/libmnl.so] [out=/lib/firmware/mediatek/mt6755_gps.bin]
       (default: the first existing of /vendor/lib/libmnl.so, /system/vendor/lib/libmnl.so,
        /mnt/vendor/lib/libmnl.so - mount the device's vendor partition there)

libmnl.so carries several images that start with the same bytes (one per chip); the one stock
mnld downloads on this tablet (44 x FE0C chunks, 61440 bytes) is identified by its SHA-256.
"""
import hashlib, os, sys

KNOWN = {  # sha256 -> (size, description)
    "ac35cea91bfa03bd8158411576d01d51644c699603855a8cc1db0bf2e4b2a332": (61440, "MT6755 (libmnl.so, mnld 2008-12-31 build)"),
    "b4fc60e97d4b381626dafc5ade5e904638784165ef391cdfd29473d06266f6b1": (61440, "MT6771 (MT6771_DSP_0064_B178)"),
    "d1b889546344ca90aa535918ef1a7ac18066bc6d1b8e1837b9db5b15fc5c467e": (61440, "MT6771 (MT6771_DSP_0064_C178)"),
}
HEADS = (
    bytes.fromhex("fb417bf3fb41c982fb414681fb412681"),
    bytes.fromhex("fb417bf3fb41ba82fb414981fb412981"),
    bytes.fromhex("974117f3974152829741e5809741c580"),
)


def find(lib):
    for head in HEADS:
        i = -1
        while True:
            i = lib.find(head, i + 1)
            if i < 0:
                break
            for sha, (size, desc) in KNOWN.items():
                img = lib[i:i + size]
                if hashlib.sha256(img).hexdigest() == sha:
                    return i, img, desc
    return None


def main():
    cands = ["/vendor/lib/libmnl.so", "/system/vendor/lib/libmnl.so", "/mnt/vendor/lib/libmnl.so"]
    src = sys.argv[1] if len(sys.argv) > 1 else next((c for c in cands if os.path.exists(c)), None)
    if not src:
        sys.exit("libmnl.so not found; pass the path of the device's vendor/lib/libmnl.so")
    dst = sys.argv[2] if len(sys.argv) > 2 else "/lib/firmware/mediatek/mt6755_gps.bin"
    r = find(open(src, "rb").read())
    if not r:
        sys.exit("no known GPS firmware image in %s" % src)
    off, img, desc = r
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    open(dst, "wb").write(img)
    print("%s: %d bytes at offset %d (%s) -> %s" % (src, len(img), off, desc, dst))


if __name__ == "__main__":
    main()
