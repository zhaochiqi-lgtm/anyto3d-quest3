# anyto3d — Quest 3 实时 2D→3D 立体窗口

[English](README.md)

把 Quest 3 里任意一个 2D 窗口**实时变成带深度的立体画面**：系统级 MediaProjection 采集一个窗口，
用 **EdgePad** 深度模型（Moonlight XR 0.5 的默认模型）估计每帧深度，按深度给左右眼做视差位移
（gather warp + occlusion），侧并排（SBS）送进 Horizon OS 的立体表面合成；
再用 GPU 运动补偿插帧把 30fps 的画面补到 90Hz。

> 状态：**原型 / 实验性**。在 Quest 3（Horizon OS，SDK 207+）上实测通过，未上架、未做多设备验证。

## 0.2 更新内容

- **新深度模型：EdgePad 512×288 fp16**（Moonlight XR 0.5 模型），LiteRT GPU delegate；旧的 ZipDepth 512×288
  保留作自动回退。
- **CPU 回退改用 MNN**：320×192 ZipDepth fp16，2 线程 CPU（取自 Thru3D 模型），替代之前慢速的 256 int8 CPU 路径
  （256 int8 保留作最后兜底）。
- **启动主菜单**：打开应用先显示主菜单（开始 / 设置 / 画面共享 / 退出）；点「开始」才弹采集窗口选择框。
- **设置页与播放中二级菜单**：3D 深度强度滑块 0.3%–1.5%（默认 0.6%）；插帧、遮挡、深度率（20/s ↔ 8/s）、
  深度模型（EdgePad GPU ↔ 320 MNN）、帧数显示、灰度深度图 开关。
- **超分 / 锐化**：CAS、SGSR1、Anime4K、FSR1 EASU，可各自开关与调强度。
- **5 个预设槽**：播放中二级菜单顶部；点 `+` 保存当前全部设置，点已保存的槽位弹出 应用 / 覆盖 / 删除。
- **局域网画面共享**（主菜单独立入口）：选择窗口后把其原始画面实时推到网页，同一 Wi‑Fi 浏览器打开
  `http://<Quest IP>:8081/` 即可观看；支持「原生」（原分辨率、~30fps）与「性能」（≤800px、~10fps）两档，
  网页断流后自动重连。
- 深度处理回退为 Moonlight XR 0.1 版流程（robust range + 时间滤波 + 固定 8px 边缘淡出 + offset map 随深度更新重算），
  保证深度帧率。

## 效果（实测，Quest 3）

| 指标 | 数值 |
|---|---|
| 采集 / 输出 | 1600×900@30fps 采集（源窗口上限）→ 90Hz 渲染 |
| 深度模型 | EdgePad 512×288 fp16，LiteRT GPU delegate，~20–23 次/秒，推理 ~19–25 ms |
| 深度时间滤波 | 每 texel 平均 τ=30ms，归一化范围 τ=150ms，2–98 百分位 robust range |
| 视差 | separation = 0.6% 画面宽（Moonlight XR "Balanced" 档）；边缘 8px 淡出 |
| occlusion | 每眼 offset map（512×288，RG 双通道）+ 2 步牛顿迭代，随深度更新重算 |
| 每帧 GPU | draw ≈ 11 ms（含 motion），motion ≈ 7.5–8.5 ms |

## 怎么用

1. 从 [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases) 下载 `anyto3d-0.2-debug.apk` 并安装：
   `adb install -r anyto3d-0.2-debug.apk`
2. 在头显应用库里启动 **「anyto3d」**，进入主菜单后点 **开始**，按提示允许「屏幕录制 / 投屏」授权（选**单个应用**）
3. 选中的 2D 窗口会被采集并显示成立体窗口（SBS，左右眼各半）。点画面上的齿轮可打开播放中二级菜单
   （预设、深度强度、各开关、超分）。
4. 主菜单的 **画面共享** 与 3D 功能独立：选窗口后把原始画面推到 `http://<Quest IP>:8081/`，同一局域网设备用浏览器打开即可。

也可以用 adb 直接启动：
```
adb shell am start -n dev.dsh.stereowindow/.StereoMirrorActivity
```

## 实现概览

```
MediaProjection (single-app) → ImageReader 1600x900 RGBA
   ├─ GLSurfaceView 每 tick（90Hz）：smoothmotion-core 运动补偿插帧 → 主 shader 逐眼视差 warp → SBS 屏幕
   └─ 独立线程（20/s）：EdgePad 512x288 (LiteRT GPU) → depthTau 滤波 → robust range → 256 深度字节流
                         → GL: offset map（occlusion gather）→ warp 用
```

- `StereoMirrorActivity.java` — 全部主逻辑：采集、深度流水线、GL renderer、warp/offset shader、菜单、预设、画面共享页。
- `CaptureFgService.java` — Android 14 要求的 `mediaProjection` 前台服务。
- `MnnDepth.java` + `cpp/mnn_depth_jni.cpp` — MNN CPU 深度回退的 JNI 桥（`jniLibs/` 内含预编译 `libMNN.so`、`libc++_shared.so`、`libmnn_depth_jni.so`）。
- `LanWebServer.java` — 局域网画面共享的内嵌 HTTP / MJPEG 服务。
- `GearView.java`、`BigThumbSeekBar.java`、`MaxHeightScrollView.java` — 自定义 UI 控件。
- 深度模型：`assets/edgepad_512x288_fp16.tflite`（GPU 默认）→ `zipdepth_512x288_fp16.tflite`（GPU 回退）
  → `zipdepth_320x192_fp16.mnn`（MNN CPU，2 线程）→ `zipdepth_256_int8dr.tflite`（CPU 最后兜底）。
- 视差/滤波数值来自 [Moonlight XR](https://github.com/Gilleece/moonlight-android-xr) 的实现与源码（见 `docs/`）。
- 运动补偿插帧用 [smoothmotion-core](https://github.com/Ivorisnoob/smoothmotion-android) 的本地补丁 AAR
  （`app/libs/smoothmotion-core-0.1.0-fixed.aar`，修了 Adreno 740 上 SEARCH shader 越界编译失败）。

### 关键常量（StereoMirrorActivity.java 顶部）

| 常量 | 值 | 说明 |
|---|---|---|
| `PARALLAX_AMOUNT` | 0.5 | 1.0 = 1.2% 全幅视差；0.5 = 0.6%（与 Moonlight Balanced 对齐；滑块 0.3–1.5%） |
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
MNN 原生库已预编译并提交在 `app/src/main/jniLibs/arm64-v8a/`，平常构建不需要 NDK。

## 目录

```
anyto3d-quest3/
├─ README.md / README.zh-CN.md
├─ docs/
│   ├─ CHANGELOG.md                   # 0.1 / 0.2 变更
│   ├─ perf_findings.md               # 性能/移植排查记录（实测数据）
│   ├─ moonlight_xr_tuning_notes.md   # Moonlight XR 可借鉴参数笔记
│   ├─ THIRD_PARTY_NOTICES.md
│   └─ licenses/
└─ source/stereowindow/               # 可独立构建的完整源码工程
   ├─ settings.gradle / build.gradle / gradle.properties
   └─ app/
      ├─ build.gradle
      ├─ libs/smoothmotion-core-0.1.0-fixed.aar
      └─ src/main/{AndroidManifest.xml, assets/*, cpp/, jniLibs/, java/…, res/…}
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

- **EdgePad** 深度模型：MIT，© 2026 The Nightfall authors — https://github.com/tB0nE/nightfall（资产取自 Moonlight XR 0.5 发布包）
- **ZipDepth** 深度模型：MIT，© Fabio Tosi — https://github.com/fabiotosi92/ZipDepth（转换自 Moonlight XR 的 fp16 资产）
- **Moonlight XR**（Gilleece/moonlight-android-xr）：借鉴其深度滤波 / 视差 / occlusion 参数与 GLSL 思路
- **MNN**（Alibaba）：Apache-2.0 — https://github.com/alibaba/MNN（CPU 深度回退运行时，预编译 Android 库）
- **smoothmotion-core**：Apache-2.0，Ivorisnoob — https://github.com/Ivorisnoob/smoothmotion-android（本地打了 1 行补丁）
- **TensorFlow Lite / LiteRT**：Apache-2.0
- Meta Horizon OS SDK（metavr-os-jsdk）

## APK

- 文件：`anyto3d-0.2-debug.apk` — 见 [Releases](https://github.com/zhaochiqi-lgtm/anyto3d-quest3/releases)
- 大小：50,661,472 bytes（debug 签名，仅供测试安装）
- SHA256：`3F12C1DEA40C808013B398DDD159DABAFC09A4472312D7388A7069E2DBD9554B`
