# Realme U1 (realme-rmx1831) — Mainline Linux & postmarketOS Port

postmarketOS device, firmware, and mainline Linux (`7.3-rc3`, `linux-postmarketos-mediatek-mt6771` `r63`) port packages for the **Realme U1 (`RMX1831`, MediaTek MT6771 Helio P70 + MT6358 PMIC)**.

## Contents

Structured to overlay directly onto a `pmaports` tree:

- `device/testing/device-realme-rmx1831/` — Device package (`deviceinfo`, `kernel-cmdline.conf`, `mtk-wifi.initd`, `wmt_loader.c`, `otgpower` + udev rule, ALSA UCM2 profile `mt6771_mt6358_tfa9890` + `HiFi.conf`, and audio udev rule)
- `device/testing/firmware-realme-rmx1831/` — Wi-Fi / BT CONSYS & Himax HX83112A touchscreen firmware bundle
- `device/testing/linux-postmarketos-mediatek-mt6771/` — Mainline `7.3_rc3-r63` kernel `APKBUILD`, `config-postmarketos-mediatek-mt6771.aarch64`, `mtk-consys-7.3.tar.gz`, and patch series (`0001`–`0024`)

## Hardware Support Status (Mainline 7.3-rc3)

Verified on `realme-rmx1831`:

- **Display & GPU:** DSI panel (`HX83112A` / `LM3697` backlight) + `Panfrost` Mali-G72 GPU + **KDE Plasma Mobile** (Wayland) + M4U IOMMU (`10205000.iommu`)
- **Touchscreen:** Himax `HX83112A` SPI (`noflash` / runtime firmware loading via `0001` + `0012`)
- **Power / Reboot / Keys:** Watchdog reboot (`0006`), MT6358 poweroff (`0007`), `LPRST` long-press power reboot & PMIC keys (`0011`), USB RNDIS peripheral (`0004`)
- **Battery:** MT6358 AUXADC fuel-gauge capacity reporting (`0016`)
- **Audio:** TFA9890 speaker amp (`0013` + `0014`), MT6358 ACCDET 3.5mm headset jack / button / headphone / mic (`0018`), and PulseAudio/ALSA UCM2 profile (`mt6771_mt6358_tfa9890`) with automatic Speaker ↔ Headphones/Headset switching (`device-realme-rmx1831` `r19`)
- **Connectivity:** Wi-Fi (`wlan0`) & Bluetooth via `mtk-consys-7.3` + `wmt_loader`
- **Sensors & Media:** Accelerometer (`LIS2HH12` SPI), magnetometer (`AK09918`), proximity + ALS (`STK3332` + `TSL2540` via `0015` + `0017`), hardware JPEG encoder (`/dev/video0`, `mtk-jpeg-enc`)

## Usage with pmbootstrap / pmaports

Copy `device/testing/*` into your local `pmaports` checkout and build:

```bash
cp -a device/testing/* /path/to/pmaports/device/testing/
pmbootstrap --aports /path/to/pmaports build linux-postmarketos-mediatek-mt6771 --arch=aarch64
pmbootstrap --aports /path/to/pmaports build device-realme-rmx1831 firmware-realme-rmx1831 --arch=aarch64
```
