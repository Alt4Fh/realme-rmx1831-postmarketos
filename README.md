# Realme U1 (realme-rmx1831) — Mainline Linux & postmarketOS Port

postmarketOS device, firmware, and mainline Linux (`7.3-rc3`, `linux-postmarketos-mediatek-mt6771` `r71`) port packages for the **Realme U1 (`RMX1831`, MediaTek MT6771 Helio P70 + MT6358 PMIC)**.

## Contents

Structured to overlay directly onto a `pmaports` tree:

- `device/testing/device-realme-rmx1831/` — Device package (`deviceinfo`, `kernel-cmdline.conf`, `mtk-wifi.initd`, `wmt_loader.c`, `fmradio.c`, `fmradio-app` + `fmradio.desktop`, `otgpower` + udev rule, `93-realme-rmx1831-consys.rules`, `plasmamobilerc` notch/cutout spacing, ALSA UCM2 profile `mt6771_mt6358_tfa9890` + `HiFi.conf`, audio udev rule, `opengps` + `opengps.initd` + `/usr/bin/gps-status`, and `libmtk_apu.so` + `mtk-apu-test` + `mtk-apu-ctl` + `mtk-apu.initd` + `mtk_apu.py`/`tflite_apu.py`/`bench_nn.py` in `/usr/lib/apu/`, `r33`)
- `device/testing/firmware-realme-rmx1831/` — Wi-Fi / BT / FM (`MT6631` patches & `fm_cust.cfg`) / GPS (`mt6771_gps.bin` `B178` DSP firmware, `MNL.bin`) / APU (`apu0.elf`, `apu1.elf` open-source Xtensa VP6 firmware) CONSYS & Himax HX83112A touchscreen firmware bundle (`r9`)
- `device/testing/linux-postmarketos-mediatek-mt6771/` — Mainline `7.3_rc3-r71` kernel `APKBUILD`, `config-postmarketos-mediatek-mt6771.aarch64`, `mtk-consys-7.3.tar.gz`, and patch series (`0001`–`0029`, excluding `0008`)

## Hardware Support Status (Mainline 7.3-rc3)

Verified on `realme-rmx1831`:

- **Display & GPU:** DSI panel (`HX83112A` / `LM3697` backlight with `0005` boost/PWM fix & perceptual brightness curve) + `Panfrost` Mali-G72 GPU + **KDE Plasma Mobile** (Wayland, with `/etc/xdg/plasmamobilerc` notch/cutout status bar clearance) + M4U IOMMU (`10205000.iommu`)
- **Touchscreen:** Himax `HX83112A` SPI (`noflash` / runtime firmware loading via `0001` + `0012`)
- **Power / Reboot / Keys:** Watchdog reboot (`0006`), MT6358 poweroff (`0007`), `LPRST` long-press power reboot & PMIC keys (`0011`), USB RNDIS peripheral (`0004`)
- **Battery:** MT6358 AUXADC fuel-gauge capacity reporting (`0016`) with charging ESR / discharge sag compensation, hysteresis, and immediate plug/unplug workqueue updates
- **Audio:** TFA9890 speaker amp (`0013` + `0014`), MT6358 ACCDET 3.5mm headset jack / button / headphone / mic (`0018`), and PulseAudio/ALSA UCM2 profile (`mt6771_mt6358_tfa9890`) with automatic Speaker ↔ Headphones/Headset switching (`device-realme-rmx1831` `r26`)
- **Connectivity & FM Radio:** Wi-Fi (`wlan0`), Bluetooth, and `MT6631` FM Radio (`fmradio_drv` -> `/dev/fm`, `FM_IOCTL_SOFT_MUTE_TUNE` seek/scan, and `CONNSYS_I2S` + 2ch ASRC AFE audio via `0025`, plus `/usr/bin/fmradio` and **FM Radio** GTK4/Libadwaita app `/usr/bin/fmradio-app`) via `mtk-consys-7.3` + `wmt_loader`
- **Sensors & Media:** Accelerometer (`LIS2HH12` SPI), magnetometer (`AK09918`), proximity + ALS (`STK3332` + `TSL2540` via `0015` + `0017`), hardware JPEG/MDP3/H.264 video encode & decode (`mtk-jpeg-enc`, `mtk-mdp3`, `mtk-vcodec-enc` via `0023`, `mtk-vcodec-dec` via `0024`)
- **Haptics, Flash & USB OTG:** MT6358 vibrator (`regulator-haptic`), `LM3642`/`AW3642` torch & flash LED (`0019`), dual-role USB OTG with `otgpower` VBUS toggle (`0020`, `device-realme-rmx1831` `r24`)
- **APU / NPU (Dual-Core Vision P6 DSPs):** Open-source Xtensa LX7/VP6 SIMD firmware (`apu0.elf`/`apu1.elf` with 512-bit `MULPA`/`VLD64`/`VST64` direct-store `4x32`/`4x16` + fused-bias requant, pre-unpacked TCM Conv2D, iDMA double-buffering, `WAITI 0` idle sleep, `TIE2APB` `APMCU_INT` hardware IRQ signaling, `TCM_PINGPONG`, and quantized `CONV2D_I8`/`DWCONV2D_I8`/`GEMM_I8`/`AVGPOOL_I8`/`MAXPOOL_I8`/`ADD_I8`/`MUL_I8`/`SOFTMAX_I8`/`CONCAT_I8`/`LUT_I8` `EXEC_GRAPH` ops — `303.07` MOPS 1C / `564.55` MOPS 2C on `32x EXEC_GRAPH`, `591.6` MOPS (`1.87x`) single-frame dual-core spatial split on `64x64x16->32` Conv2D, `193.3 us`/RPC small-RPC latency), `mtk_apu_rproc` (`0026`, true VP6 → ARM `GIC_SPI 292/293` hardware IRQ mode + idle clock-gating + `clk_set_parent` OPP DVFS across `525/450/416/364/312/208` MHz), `drm_apu`/`drm_mtk_apu` (`/dev/dri/renderD129` via `0027`, `0028`, `0029`, on-demand `rproc_boot`/`rproc_shutdown` `autosuspend_ms`), `mtk-apu.initd` (`mtk-apu-ctl`), `libmtk_apu.so` (async `submit`/`wait` + `conv2d_i8_dual`/`gemm_i8_dual`), `mtk-apu-test`, `mtk_apu.py`/`bench_nn.py`, and zero-dependency `.tflite` FlatBuffer compiler/runner (`tflite_apu.py` verified at `0 LSB` across 13-op SE-ConcatNet) (`Tinnci/mt8183-apu` port — keep for local/personal builds per upstream AI policy)

## Not Working

- **Cellular Modem (Calls, SMS, Mobile Data):** No mainline MT6771 CCCI modem IPC driver or device tree support (`ModemManager` fails with no modem detected).
- **Cameras (Rear & Front):** No MT6771 camera ISP (`seninf`/`cam`) or image sensor drivers/DT nodes enabled (`/dev/video0`–`/dev/video3` are only JPEG, MDP3, and video codec M2M devices).
- **Fingerprint Reader (`fpc1020`):** Not wired in mainline device tree or supported in userspace.
- **GPS (Partial / No Fix Yet — TODO):**
  - Open-source `opengps-mtk` engine (`ogps.py`, `opengps.initd`, `gpsd`, `/usr/bin/gps-status`) + `mt6771_gps.bin` (`MT6771_DSP_0064_B178`, `61440` bytes) replaced proprietary `mnld`/`libmnl.so`.
  - Working: `/dev/gps_emi` `ioctl(1)` + `/dev/stpgps` (`O_NONBLOCK`) firmware upload (`44` chunks), `GPIO169` LNA pin active high, IGS broadcast ephemeris download, and `FE29` GPS/GLONASS channel tracking up to `bit-sync` (`state=32`, indoor `C/N0` `14–27 dB-Hz`).
  - **Fix later (TODO):** Satellites remain at `locked=0` (do not advance from `state=32` `bit-sync` to `state=64` `LOCKED`, so `gpsd` receives no NMEA fix). Needs follow-up on: (1) open-sky / outdoor `C/N0 >= 28 dB-Hz` testing, (2) removing/tuning the 3-second Doppler bin reset (`epochs % 3 == 0` in `ogps.py` which aborts channels at `bit-sync`), and (3) verifying MT6771 `FE08`/`FE01`/`FE10` clock and RF config parameters vs MT6755 defaults.

## Usage with pmbootstrap / pmaports

Copy `device/testing/*` into your local `pmaports` checkout and build:

```bash
cp -a device/testing/* /path/to/pmaports/device/testing/
pmbootstrap --aports /path/to/pmaports build linux-postmarketos-mediatek-mt6771 --arch=aarch64
pmbootstrap --aports /path/to/pmaports build device-realme-rmx1831 firmware-realme-rmx1831 --arch=aarch64
```
