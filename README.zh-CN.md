# anyto3d — Quest 3 实时 2D→3D 立体窗口

[English](README.md)

把 Quest 3 里任意一个 2D 窗口**实时变成带深度的立体画面**：系统级 MediaProjection 采集一个窗口，
用 ZipDepth 深度模型估计每帧深度，按深度给左右眼做视差位移（gather warp + occlusion），
侧并排（SBS）送进 Horizon OS 的立体表面合成；再用 GPU 运动补偿插帧把 30fps 的画面补到 90Hz。

> 状态：**原型 / 实验性**。在 Quest 3（Horizon OS，SDK 207+）上实测通过，未上架、未做多设备验证。

## 效果（实测，Quest 3）

| 指标 | 数值 |
|---|---|
| 采集 / 输出 | 1600×900@30fps 采集（源窗口上限）→ 90Hz 渲染（draws≈160/2s） |
| 深度模型 | ZipDepth 512×288 fp16，LiteRT GPU delegate，20 次/秒，推理 ~19–21 ms |
| 深度时间滤波 | 每 texel 平均 τ=30ms，归一化范围 τ=150ms，2–98 百分位 robust range |
| 视差 | separation = 0.6% 画面宽（Moonlight XR "Balanced" 档）；边缘 8px 淡出 |
| occlusion | 每眼 offset map（512×288，RG 双通道）+ 2 步牛顿迭代 |
| 每帧 GPU | draw ≈ 11 ms（含 motion），motion ≈ 7.5–8.5 ms |

## 怎么用

1. 从 [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases) 下载 `anyto3d-0.1-debug.apk` 并安装：`adb install -r anyto3d-0.1-debug.apk`
2. 在头显的应用库里启动 **「anyto3d」**，按提示允许「屏幕录制 / 投屏」授权（选**单个应用**）
3. 选中的 2D 窗口会被采集，并显示成立体窗口（SBS，左右眼各半）

也可以用 adb 直接启动：
```
adb shell am start -n dev.dsh.stereowindow/.StereoMirrorActivity
```

## 实现概览

```
MediaProjection (single-app) → ImageReader 1600x900 RGBA
   ├─ GLSurfaceView 每 tick（90Hz）：smoothmotion-core 运动补偿插帧 → 主 shader 逐眼视差 warp → SBS 屏幕
   └─ 独立线程（20/s）：ZipDepth 512x288 (LiteRT GPU) → depthTau 滤波 → robust range → 256 深度字节流
                         → GL: offset map（occlusion gather）→ warp 用
```

- `StereoMirrorActivity.java` — 全部主逻辑：采集、深度流水线、GL renderer、warp/offset shader。
- `CaptureFgService.java` — Android 14 要求的 `mediaProjection` 前台服务。
- 深度模型 `assets/zipdepth_512x288_fp16.tflite`（Quest 3 GPU 档）+ `zipdepth_256_int8dr.tflite`（CPU 回退）。
- 视差/滤波数值来自 [Moonlight XR](https://github.com/Gilleece/moonlight-android-xr) 的实现与源码（见 `docs/`）。
- 运动补偿插帧用 [smoothmotion-core](https://github.com/Ivorisnoob/smoothmotion-android) 的本地补丁 AAR
  （`app/libs/smoothmotion-core-0.1.0-fixed.aar`，修了 Adreno 740 上 SEARCH shader 越界编译失败）。

### 关键常量（StereoMirrorActivity.java 顶部）

| 常量 | 值 | 说明 |
|---|---|---|
| `PARALLAX_AMOUNT` | 0.5 | 1.0 = 1.2% 全幅视差；0.5 = 0.6%（与 Moonlight Balanced 对齐） |
| `DEPTH_RATE_GPU` | 20 | 次/秒（时间判定，非按帧） |
| `DEPTH_TAU_MS` / `RANGE_TAU_MS` | 30 / 150 | 深度时间平均 / 归一化范围平滑 |
| `EDGE_FADE_PX` / `SRC_INSET_PX` | 8 / 0.5 | warp 边缘淡出 / 采样内缩 |

## 构建

要求：JDK 17、Android SDK（compileSdk 36、build-tools 35）、Gradle 8.13。
仓库**不含** gradle wrapper：用系统 Gradle 8.13 执行。

```
cd source/stereowindow
gradle assembleDebug
# 产物: app/build/outputs/apk/debug/app-debug.apk
```

依赖：`com.meta.metavr:metavr-os-jsdk:207`（compileOnly，Horizon OS 立体表面 API）、
`org.tensorflow:tensorflow-lite(-gpu)(-gpu-api):2.16.1`、`kotlin-stdlib:2.2.10`、本地 AAR。

## 目录

```
anyto3d-quest3/
├─ README.md / README.zh-CN.md
├─ docs/
│   ├─ perf_findings.md               # 性能/移植排查记录（实测数据）
│   ├─ moonlight_xr_tuning_notes.md   # Moonlight XR 可借鉴参数笔记
│   ├─ THIRD_PARTY_NOTICES.md
│   └─ licenses/zipdepth_LICENSE.txt
└─ source/stereowindow/               # 可独立构建的最小源码工程
   ├─ settings.gradle / build.gradle / gradle.properties
   └─ app/
      ├─ build.gradle
      ├─ libs/smoothmotion-core-0.1.0-fixed.aar
      └─ src/main/{AndroidManifest.xml, assets/*.tflite, java/…, res/…}
```

APK 通过 **Releases** 发布（不放进仓库）。

## 已知限制 / 未完成

- **声音**：3D 窗口不发声。Quest 3 的「窗口中的空间音频」会把 2D 源窗口的声音按它的位置（侧面）定位，
  看 3D 窗口时声音偏一侧。尝试过 `AudioPlaybackCapture`→`AudioTrack` 克隆，实测 `rms=0`（读到全静音）后放弃；
  另一个方向是关掉系统的「窗口中的空间音频」全局开关（设置 → 声音 → Spatial audio for windows），程序内未实现。
- 源窗口自身只有 30fps（采集上限），90Hz 输出靠 smoothmotion 插帧。
- 深度模型首次启动有几秒 GPU delegate 预热（偶发一次 draw 70ms）。
- 仅 Quest 3 / Horizon OS SDK 207+ 验证；其它 Horizon OS 设备未测。
- 深度模型推理在 GPU 上，与插帧共用 Adreno 740：实测功耗上去后 draw 偶尔抖动。

## 第三方与许可

- **ZipDepth** 深度模型：MIT，© Fabio Tosi — https://github.com/fabiotosi92/ZipDepth（转换自 Moonlight XR 的 fp16 资产）
- **Moonlight XR**（Gilleece/moonlight-android-xr）：借鉴其深度滤波 / 视差 / occlusion 参数与 GLSL 思路
- **smoothmotion-core**：Apache-2.0，Ivorisnoob — https://github.com/Ivorisnoob/smoothmotion-android（本地打了 1 行补丁）
- **TensorFlow Lite / LiteRT**：Apache-2.0
- Meta Horizon OS SDK（metavr-os-jsdk）

## APK

- 文件：`anyto3d-0.1-debug.apk` — 见 [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases)
- 大小：23,622,318 bytes（debug 签名，仅供测试安装）
- SHA256：`A2965FE3E04CE124E2FFCA2A85F5BDA008F0ADCAB6D2385EBD75959BA7D3CC15`
