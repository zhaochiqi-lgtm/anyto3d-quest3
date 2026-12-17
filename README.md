# anyto3d — real-time 2D→3D window for Quest 3

[简体中文](README.zh-CN.md)

Turn any 2D window on Quest 3 into a **depth-enabled stereo picture in real time**: system-level MediaProjection
captures a single window, the ZipDepth depth model estimates per-frame depth, each eye gets a depth-based
parallax displacement (gather warp + occlusion), and the result is sent side-by-side (SBS) into Horizon OS's
stereo surface composition; GPU motion-compensated frame interpolation then lifts the 30 fps source to 90 Hz.

> Status: **prototype / experimental**. Tested on Quest 3 (Horizon OS, SDK 207+). Not in any store; not tested on other devices.

## Results (measured on Quest 3)

| Metric | Value |
|---|---|
| Capture / output | 1600×900@30 fps capture (source window limit) → 90 Hz render (draws ≈ 160 / 2 s) |
| Depth model | ZipDepth 512×288 fp16, LiteRT GPU delegate, 20/s, inference ~19–21 ms |
| Depth temporal filter | per-texel mean τ=30 ms, range normalization τ=150 ms, 2–98 percentile robust range |
| Parallax | separation = 0.6% of frame width (Moonlight XR "Balanced"); 8 px edge fade |
| Occlusion | per-eye offset map (512×288, RG two channels) + 2-step Newton iteration |
| Per-frame GPU | draw ≈ 11 ms (incl. motion), motion ≈ 7.5–8.5 ms |

## Usage

1. Download `anyto3d-0.1-debug.apk` from [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases) and install it: `adb install -r anyto3d-0.1-debug.apk`
2. Launch **anyto3d** from the headset app library and grant the screen-recording / casting permission when prompted (choose **a single app**)
3. The selected 2D window is captured and shown as a stereo window (SBS, half per eye)

You can also start it from adb:
```
adb shell am start -n dev.dsh.stereowindow/.StereoMirrorActivity
```

## Implementation overview

```
MediaProjection (single-app) → ImageReader 1600x900 RGBA
   ├─ GLSurfaceView every tick (90Hz): smoothmotion-core motion-compensated interpolation → main shader per-eye parallax warp → SBS screen
   └─ separate thread (20/s): ZipDepth 512x288 (LiteRT GPU) → depthTau filter → robust range → 256-level depth byte stream
                         → GL: offset map (occlusion gather) → used by warp
```

- `StereoMirrorActivity.java` — all main logic: capture, depth pipeline, GL renderer, warp/offset shaders.
- `CaptureFgService.java` — the `mediaProjection` foreground service required by Android 14.
- Depth models: `assets/zipdepth_512x288_fp16.tflite` (Quest 3 GPU path) + `zipdepth_256_int8dr.tflite` (CPU fallback).
- Parallax / filter values follow the implementation and source of [Moonlight XR](https://github.com/Gilleece/moonlight-android-xr) (see `docs/`).
- Motion-compensated interpolation uses a locally patched [smoothmotion-core](https://github.com/Ivorisnoob/smoothmotion-android) AAR
  (`app/libs/smoothmotion-core-0.1.0-fixed.aar`; fixes a SEARCH shader out-of-bounds compile failure on Adreno 740).

### Key constants (top of StereoMirrorActivity.java)

| Constant | Value | Meaning |
|---|---|---|
| `PARALLAX_AMOUNT` | 0.5 | 1.0 = 1.2% full-frame parallax; 0.5 = 0.6% (matches Moonlight Balanced) |
| `DEPTH_RATE_GPU` | 20 | times per second (time-based, not per frame) |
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

## Layout

```
anyto3d-quest3/
├─ README.md / README.zh-CN.md
├─ docs/
│   ├─ perf_findings.md               # performance / porting notes (measured data)
│   ├─ moonlight_xr_tuning_notes.md   # Moonlight XR parameter notes
│   ├─ THIRD_PARTY_NOTICES.md
│   └─ licenses/zipdepth_LICENSE.txt
└─ source/stereowindow/               # minimal, self-contained buildable project
   ├─ settings.gradle / build.gradle / gradle.properties
   └─ app/
      ├─ build.gradle
      ├─ libs/smoothmotion-core-0.1.0-fixed.aar
      └─ src/main/{AndroidManifest.xml, assets/*.tflite, java/…, res/…}
```

The APK is distributed through **Releases** (not committed to the repo).

## Known limitations / not done

- **Audio**: the 3D window produces no sound of its own. Quest 3's "Spatial audio for windows" positions the 2D source window's sound at its physical spot (to one side), so the audio feels off to one side when looking at the 3D window. Tried `AudioPlaybackCapture`→`AudioTrack` cloning: it read pure silence (`rms=0`), so it was dropped. The other route is turning off the system's "Spatial audio for windows" global switch (Settings → Sound → Spatial audio for windows) — not implemented in-app.
- The source window itself is 30 fps max (capture limit); 90 Hz output comes from smoothmotion interpolation.
- The depth model's first launch takes a few seconds of GPU delegate warm-up (an occasional 70 ms draw).
- Verified on Quest 3 / Horizon OS SDK 207+ only; other Horizon OS devices untested.
- Depth inference runs on the GPU and shares the Adreno 740 with interpolation: draw time can jitter under load.

## Third-party & licenses

- **ZipDepth** depth model: MIT, © Fabio Tosi — https://github.com/fabiotosi92/ZipDepth (converted from Moonlight XR's fp16 assets)
- **Moonlight XR** (Gilleece/moonlight-android-xr): depth filtering / parallax / occlusion parameters and GLSL ideas
- **smoothmotion-core**: Apache-2.0, Ivorisnoob — https://github.com/Ivorisnoob/smoothmotion-android (locally patched, 1 line)
- **TensorFlow Lite / LiteRT**: Apache-2.0
- Meta Horizon OS SDK (metavr-os-jsdk)

## APK

- File: `anyto3d-0.1-debug.apk` — see [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases)
- Size: 23,622,318 bytes (debug-signed, for testing only)
- SHA256: `A2965FE3E04CE124E2FFCA2A85F5BDA008F0ADCAB6D2385EBD75959BA7D3CC15`
