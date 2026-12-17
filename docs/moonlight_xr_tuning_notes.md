# Moonlight XR（Gilleece/moonlight-android-xr）可借鉴的参数 / 优化（2026-12-17）

来源：README(vendored 的 moonlight_android_xr_README.md) + 反编译 moonlight-xr-apk（classes.dex / libxr-renderer.so）
+ GitHub 源码 Gilleece/moonlight-android-xr（gh_*.c / gh_XrRenderer.java / gh_PreferenceConfiguration.java 等）。

## 1) 3D 视差参数（分离/收敛）
- 单位：separation 存「千分之一个画面宽」的十分位 → vrStereoSeparation=6 → 0.006 (0.6% frame width)。
  ZipDepth 默认 6 (0.6%)，MiDaS 默认 5 (0.5%)。
  预设：Comfort = 默认−3 步 (0.3%)，Balanced = 默认，Strong = 默认+3 步 (0.9%)。
  轨道范围 0..15（最大 COG_SEP_MAX=0.015 = 1.5%），一步 0.1%（存值 1）。
- 收敛 convergence 默认 50 → /100 = 0.5；shader 里用 (depth − convergence)。
- 我们的 StereoMirrorActivity 现在：k = eye*0.012*amount*(d−0.5)，amount=1 → 满幅 ±0.6% 位移
  = 总视差 1.2% ⇒ 相当于 Moonlight 的 1.2% 档（比 Strong 0.9% 还大，接近轨道上限 1.5%）。
  对到 Moonlight Balanced 0.6%（→ 我们 amount≈0.5）；若想保守做 Comfort，amount≈0.25。
- depth tone curve：v = conv + kg*(low−conv) + kl*(norm−low)，默认 kg=1.0, kl=vrDepthScale/100=1.0（即不动）。
  low = box-blur 半径 11 (按 256 图算, 随 map 尺寸缩放)。kl>1 抬局部细节（他们测 +40% 边界深度感、略少 clipping）。
  vrDepthScale 档默认 100（=1.0）。

## 2) warp shader 细节（xr_shaders.c 的 warp shader）
- 边缘衰减 u_edgeFade = EDGE_FADE_PX / videoWidth，EDGE_FADE_PX=8（最大 64）。
  我们：smoothstep(0,0.035,min(x,1−x)) ≈ 56px@1600（0.035），比他们大 7 倍。改成 8/videoWidth。
- u_srcInset = 0.5 / videoWidth（采样夹在画框内半像素）；seamInset 每眼 1 texel。
- u_occlusion = 1（默认开）→ 预生成 u_offsets (RG 两通道 per eye)：
  沿扫描线找最近表面（bestD/bestOff，reach = ceil(|dispTexels|*max(conv,1−conv))+2），
  warp 用 2 次牛顿迭代解 tc.x − v.x + disp*(d0−conv)=0，slope 下限 0.25，步长夹 ±4h。
  直接替代我们现在的 2 次定点的 x = base.x + k*edge*(d−0.5)。（防剪影涂抹/背景拉伸）
- u_dispTexels = separation * upsampleWidth（upsample 宽度 = depth map 纹理宽）
- depthCubic=0 默认（4K 下 1.1~1.3ms GPU，不值）；depthSharp=0 默认。
- 开销实测：warp 1.3 ms GPU @1080p，4.7 ms @4K。

## 3) 深度图时间滤波（关键！）
- depthTauMs = 30：每 texel 一阶平均，alpha = 1 − exp(−dt/tau)（按真实时间，不按帧）。
- rangeTauMs = 150：lo/hi 的 smoother 独立做，防归一化跳变。
- robustRange：用直方图取 2% 与 98% 分位（不是 min/max）。他们实测一帧 2–98 跨度 638 / min-max 805 →
  单纯 min/max 浪费 20% 量程。（我们 runDepth 现在用 min/max 归一化 → 可改）
- depthStableBlend：按 movement 加权：movement = min(1, |x−a|*scale*12);
  weight = alpha*0.32 + (1−alpha*0.32)*movement² → 小抖动压住、运动/切场景快速跟随。
- 场景切（scene cut）检测：重置 depthTau 与 range 两个平均。

## 4) 深度管线的流水线 / 速率
- DEPTH_PAIRS = 2（两对 staging buffer）：帧循环永不等待模型，没空闲 pair 就 skip 这一帧。
  我们：单 buffer + depthBusy → 可改双缓冲。
- 深度速率是「按时间」判 due（nativeDepthDue），DEPTH_RATE_DEFAULT 20/s，范围 5..45（Gen1 12）。
  我们：`now − lastDepthRun < 120` → ~8/s。可提到 20/s（要换 512x288 fp16 GPU 才行）。
- 模型尺寸：Quest 3 (XR2 Gen2) → zipdepth_512x288_fp16 on GPU（~15–16ms/map）；256 int8 是 Gen1 的 CPU 档（我们 48ms）。
  他们实测 ZipDepth ~15ms，MiDaS ~24ms（Quest3，idle）。
- 深度滞后大约 50ms（depth 比画面老，靠 upsample 的与颜色边缘对齐（guided filter）掩盖）。
- 自适应 governor：掉帧先砍 depth rate（减半），再降 display rate（不低于 72Hz），稳定后再涨。

## 5) 深度图 upscale（edge-aware guided filter）
- 5×5，SIGMA_S = 1.5，sigmaR = upsampleSigmaR = 0.25（测过最优；同 5px 边缘、1/10 speckle）。
- 可选 sharpen：u_sharp = depthSharp（默认 0），logistic(24*(u−0.5)) 的 snap（u 是 (d−lo)/(hi−lo)），
  FLAT=0.05 以下不去 snap。
- 它把 depth 存 RGBA：RGB=该帧的 guide 颜色，A=depth。

## 6) 其他
- 显示率跟随流帧率（60fps→120Hz；72Hz 底）。
- 画面控制 grade：brightness/contrast/gamma/saturation（我们没做）。
- 超采样 supersample、锐化 sharpening 各三档（0..2）。
- 立体（packed SBS）支持。
- 视角/屏幕尺寸：distance, screen size, curvature（我们不用，VR 是 2D 窗口直投）。

## 我们（StereoMirrorActivity）可立刻改的优先项
1. robustRange（2–98 分位）+ 30ms depthTau + 150ms rangeTau + depthStableBlend  → 深度图稳、少闪、不出满幅跳变。
2. 边缘衰减 8px（不是 3.5% 画宽）。
3. amount 对到 Moonlight 默认 0.6%（现在 1.2%）；或做 3 档（0.3/0.6/0.9）。
4. 换 512x288 fp16 GPU 模型 + depth rate 20/s，双缓冲 pair（帧循环不等模型）。
5. 加 occlusion gather（offset 预计算 + 迭代 warp）。
6. depthLocal/depthGlobal tone curve（先把 low-pass 半径 11 的 split 做了，可默认不动）。
7. 深度 upscale 用 color-guided 5×5（sigmaR 0.25）。

## 落地状态（同日晚，StereoMirrorActivity.java，BUILD SUCCESSFUL）
- 已实现：occlusion gather（OFFSET_FRAGMENT_SRC 移植 + 512x288 offset map RG 左右眼 + warp 2 次牛顿迭代，失败回退 2 次定点）；
  512x288 fp16 GPU delegate（setPrecisionLossAllowed/SUSTAINED_SPEED/kernel cache，失败回退 256 int8 CPU）；
  时间判定 20/s（GPU）/ 8/s（CPU fallback）；depthPairs[2] 双缓冲，忙就跳帧；
  STAT 新增 dps= 字段；onDestroy 释放 gpuDelegate。
- 尚未实测（adb devices 为空）。设备上线后：adb install -r app-debug.apk → 看 logcat "depth 512x288 GPU delegate ok"、
  "offset map allocated 512x288"、STAT 的 dps≈20、motion、draw。
