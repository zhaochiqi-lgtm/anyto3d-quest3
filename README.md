# anyto3d — real-time 2D→3D window for Quest 3

[简体中文](README.zh-CN.md)

Turn any 2D window on Quest 3 into a **depth-enabled stereo picture in real time**: system-level MediaProjection
captures a single window, the **EdgePad** depth model (Moonlight XR 0.5 default) estimates per-frame depth, each eye
gets a depth-based parallax displacement (gather warp + occlusion), and the result is sent side-by-side (SBS) into
Horizon OS's stereo surface composition; GPU motion-compensated frame interpolation then lifts the 30 fps source to 90 Hz.

> Status: **prototype / experimental**. Tested on Quest 3 (Horizon OS, SDK 207+). Not in any store; not tested on other devices.

## What's new in 0.2

- **New depth model: EdgePad 512×288 fp16** (the Moonlight XR 0.5 model) on the LiteRT GPU delegate, with the previous
  ZipDepth 512×288 kept as an automatic fallback.
- **CPU fallback via MNN**: 320×192 ZipDepth fp16 on 2 CPU threads (from the Thru3D model), replacing the slow 256 int8
  CPU path, which is kept as a last resort.
- **Start menu**: launch shows a menu (Start / Settings / Screen sharing / Exit); the capture picker only appears after Start.
- **Settings & in-play sub-menu**: 3D depth strength slider 0.3–1.5% (default 0.6%), toggles for frame interpolation,
  occlusion, depth rate (20/s ↔ 8/s), depth model (EdgePad GPU ↔ 320 MNN), FPS overlay, grayscale depth map.
- **Super resolution / sharpening**: CAS, SGSR1, Anime4K, FSR1 EASU, each with on/off and strength.
- **5 preset slots** at the top of the in-play sub-menu: tap `+` to save all current settings; tap a saved slot for
  Apply / Overwrite / Delete.
- **LAN screen sharing** (separate top-level entry): pick a window and its raw picture is streamed to a web page on
  the same Wi‑Fi (`http://<quest-ip>:8081/`), with Native (original resolution, ~30 fps) and Performance
  (≤800 px, ~10 fps) modes; the web page reconnects automatically.
- Depth processing was reverted to the 0.1 Moonlight XR pipeline (robust range + temporal filter + fixed 8 px edge
  fade + offset map updated when depth updates) to keep the full depth frame rate.

## Results (measured on Quest 3)

| Metric | Value |
|---|---|
| Capture / output | 1600×900@30 fps capture (source window limit) → 90 Hz render |
| Depth model | EdgePad 512×288 fp16, LiteRT GPU delegate, ~20–23 maps/s, inference ~19–25 ms |
| Depth temporal filter | per-texel mean τ=30 ms, range normalization τ=150 ms, 2–98 percentile robust range |
| Parallax | separation = 0.6% of frame width (Moonlight XR "Balanced"); 8 px edge fade |
| Occlusion | per-eye offset map (512×288, RG two channels) + 2-step Newton iteration, recomputed when depth updates |
| Per-frame GPU | draw ≈ 11 ms (incl. motion), motion ≈ 7.5–8.5 ms |

## Usage

1. Download `anyto3d-0.2-debug.apk` from [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases) and install it:
   `adb install -r anyto3d-0.2-debug.apk`
2. Launch **anyto3d** from the headset app library. The start menu appears; tap **开始** (Start) and grant the
   screen-recording / casting permission (choose **a single app**)
3. The selected 2D window is captured and shown as a stereo window (SBS, half per eye). Hover/click the gear to open
   the in-play sub-menu (presets, depth strength, toggles, super resolution).
4. **画面共享** (Screen sharing) on the start menu is independent of 3D: it picks a window and serves its raw picture
   to `http://<quest-ip>:8081/` for browsers on the same LAN.

You can also start it from adb:
```
adb shell am start -n dev.dsh.stereowindow/.StereoMirrorActivity
```

## Implementation overview

```
MediaProjection (single-app) → ImageReader 1600x900 RGBA
   ├─ GLSurfaceView every tick (90Hz): smoothmotion-core motion-compensated interpolation → main shader per-eye parallax warp → SBS screen
   └─ separate thread (20/s): EdgePad 512x288 (LiteRT GPU) → depthTau filter → robust range → 256-level depth byte stream
                         → GL: offset map (occlusion gather) → used by warp
```

- `StereoMirrorActivity.java` — all main logic: capture, depth pipeline, GL renderer, warp/offset shaders, menus, presets, LAN sharing page.
- `CaptureFgService.java` — the `mediaProjection` foreground service required by Android 14.
- `MnnDepth.java` + `cpp/mnn_depth_jni.cpp` — JNI bridge for the MNN CPU depth fallback (prebuilt `libMNN.so`, `libc++_shared.so`, `libmnn_depth_jni.so` in `jniLibs/`).
- `LanWebServer.java` — embedded HTTP/MJPEG server for the LAN screen sharing page.
- `GearView.java`, `BigThumbSeekBar.java`, `MaxHeightScrollView.java` — custom UI widgets.
- Depth models: `assets/edgepad_512x288_fp16.tflite` (GPU, default) → `zipdepth_512x288_fp16.tflite` (GPU fallback)
  → `zipdepth_320x192_fp16.mnn` (MNN CPU, 2 threads) → `zipdepth_256_int8dr.tflite` (last-resort CPU).
- Parallax / filter values follow the implementation and source of [Moonlight XR](https://github.com/Gilleece/moonlight-android-xr) (see `docs/`).
- Motion-compensated interpolation uses a locally patched [smoothmotion-core](https://github.com/Ivorisnoob/smoothmotion-android) AAR
  (`app/libs/smoothmotion-core-0.1.0-fixed.aar`; fixes a SEARCH shader out-of-bounds compile failure on Adreno 740).

### Key constants (top of StereoMirrorActivity.java)

| Constant | Value | Meaning |
|---|---|---|
| `PARALLAX_AMOUNT` | 0.5 | 1.0 = 1.2% full-frame parallax; 0.5 = 0.6% (matches Moonlight Balanced; slider 0.3–1.5%) |
| `DEPTH_RATE_GPU` | 20 | maps per second (time-based, not per frame) |
| `DEPTH_TAU_MS` / `RANGE_TAU_MS` | 30 / 150 | depth temporal average / normalized-range smoothing |
| `EDGE_FADE_PX` / `SRC_INSET_PX` | 8 / 0.5 | warp edge fade / sampling inset |

## Build

Requirements: JDK 17, Android SDK (compileSdk 36, build-tools 35), Gradle 8.13.
The repository has **no** Gradle wrapper: use a system Gradle 8.13.

```
cd source/stereowindow
gradle assembleDebug
# output: app/build/outputs/apk/debug/app-debug.apk
```

Dependencies: `com.meta.metavr:metavr-os-jsdk:207` (compileOnly, Horizon OS stereo surface API),
`org.tensorflow:tensorflow-lite(-gpu)(-gpu-api):2.16.1`, `kotlin-stdlib:2.2.10`, plus the local AAR.
The MNN native libraries are prebuilt and committed under `app/src/main/jniLibs/arm64-v8a/`, so an NDK is not needed to build.

## Layout

```
anyto3d-quest3/
├─ README.md / README.zh-CN.md
├─ docs/
│   ├─ CHANGELOG.md                   # 0.1 / 0.2 changes
│   ├─ perf_findings.md               # performance / porting notes (measured data)
│   ├─ moonlight_xr_tuning_notes.md   # Moonlight XR parameter notes
│   ├─ THIRD_PARTY_NOTICES.md
│   └─ licenses/
└─ source/stereowindow/               # self-contained buildable project
   ├─ settings.gradle / build.gradle / gradle.properties
   └─ app/
      ├─ build.gradle
      ├─ libs/smoothmotion-core-0.1.0-fixed.aar
      └─ src/main/{AndroidManifest.xml, assets/*, cpp/, jniLibs/, java/…, res/…}
```

The APK is distributed through **Releases** (not committed to the repo).

## Known limitations / not done

- **Audio**: the 3D window produces no sound of its own. Quest 3's "Spatial audio for windows" positions the 2D source window's sound at its physical spot (to one side), so the audio feels off to one side when looking at the 3D window. Tried `AudioPlaybackCapture`→`AudioTrack` cloning: it read pure silence (`rms=0`), so it was dropped. The other route is turning off the system's "Spatial audio for windows" global switch (Settings → Sound → Spatial audio for windows) — not implemented in-app.
- The source window itself is 30 fps max (capture limit); 90 Hz output comes from smoothmotion interpolation.
- The depth model's first launch takes a few seconds of GPU delegate warm-up (an occasional 70 ms draw).
- Verified on Quest 3 / Horizon OS SDK 207+ only; other Horizon OS devices untested.
- Depth inference runs on the GPU and shares the Adreno 740 with interpolation: draw time can jitter under load.

## Third-party & licenses

- **EdgePad** depth model: MIT, © 2026 The Nightfall authors — https://github.com/tB0nE/nightfall (asset taken from the Moonlight XR 0.5 release)
- **ZipDepth** depth model: MIT, © Fabio Tosi — https://github.com/fabiotosi92/ZipDepth (converted from Moonlight XR's fp16 assets)
- **Moonlight XR** (Gilleece/moonlight-android-xr): depth filtering / parallax / occlusion parameters and GLSL ideas
- **MNN** (Alibaba): Apache-2.0 — https://github.com/alibaba/MNN (CPU depth fallback runtime, prebuilt Android libs)
- **smoothmotion-core**: Apache-2.0, Ivorisnoob — https://github.com/Ivorisnoob/smoothmotion-android (locally patched, 1 line)
- **TensorFlow Lite / LiteRT**: Apache-2.0
- Meta Horizon OS SDK (metavr-os-jsdk)

## APK

- File: `anyto3d-0.2-debug.apk` — see [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases)
- Size: 50,661,472 bytes (debug-signed, for testing only)
- SHA256: `3F12C1DEA40C808013B398DDD159DABAFC09A4472312D7388A7069E2DBD9554B`
