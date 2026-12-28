# Changelog

## 0.2 — 2026-12-29

### Depth / 3D
- New default GPU depth model: **EdgePad 512×288 fp16** (`edgepad_512x288_fp16.tflite`, the Moonlight XR 0.5 model);
  ZipDepth 512×288 is kept as an automatic fallback.
- CPU fallback switched to **MNN 320×192 ZipDepth fp16** (2 CPU threads) via a JNI bridge
  (`libMNN.so`, `libc++_shared.so`, `libmnn_depth_jni.so`); TFLite 256 int8 remains as the last resort.
- Depth post-processing reverted to the 0.1 Moonlight XR pipeline (temporal filter τ=30 ms, robust range τ=150 ms,
  2–98 percentile, fixed 8 px edge fade, offset map recomputed when depth updates) — fixes the low depth rate of the
  experimental stabilizer build.
- Fixed a crash/stall when switching depth models while running (stale null scene-cut buffers).

### Controls / UI
- Start menu (开始 Start / 设置 Settings / 画面共享 Screen sharing / 退出 Exit); capture picker opens after Start.
- In-play sub-menu: 5 preset slots (tap `+` to save all settings; tap a saved slot for Apply / Overwrite / Delete),
  3D depth strength slider 0.3–1.5% (default 0.6%), toggles: frame interpolation, occlusion, depth rate (20/s ↔ 8/s),
  depth model (EdgePad GPU ↔ 320 MNN), FPS overlay, grayscale depth map.
- Super resolution / sharpening options: CAS, SGSR1, Anime4K, FSR1 EASU — on/off and strength each.
- Settings page with reset-to-defaults (二次确认).

### LAN screen sharing (independent of 3D)
- New top-level 画面共享 entry: pick a window with the system chooser and the raw captured picture is served as
  MJPEG at `http://<quest-ip>:8081/` (`/stream`, `/snapshot.jpg`) for browsers on the same LAN.
- Native mode (original resolution ~1600×856, 30 fps, JPEG 88) and Performance mode (≤800 px, ~10 fps, JPEG 75).
- Web page uses canvas + fetch with automatic reconnect (no manual refresh after stream restarts).

## 0.1 — 2026-12-18

- Initial public release: real-time 2D window → SBS stereo window on Quest 3.
- ZipDepth 512×288 fp16 on LiteRT GPU delegate, parallax 0.6% (0.3–1.5% slider), occlusion offset map + 2-step Newton,
  8 px edge fade, smoothmotion 30→90 Hz interpolation, CAS/SGSR1/Anime4K/FSR1 EASU options.
