# StereoMirror 性能排查记录（2026-12-16）

## 结论：30fps 的瓶颈在「窗口采集」本身，不在我们的处理管线

| 实验 | 结果 |
|---|---|
| 关掉深度推理（DEPTH_ENABLED=false） | 30.0 fps → 上限就是采集端 |
| 采集分辨率 1600x900 → 640x360 | 仍 30.0 fps → 与带宽/像素量无关 |
| ImageReader maxImages 3 → 8 | 仍 30.0 fps → 不是缓冲区饥饿 |
| ImageReader Surface setFrameRate(60 FIXED_SOURCE) | 仍 30.0 fps → 对 MediaProjection 虚拟屏无效 |
| 连续渲染模式 GLSurfaceView.RENDERMODE_CONTINUOUSLY | draws≈90/s（90Hz vsync）→ 渲染循环不受 30 限 |
| 源窗口 hghubx 自己 gfxinfo | 30.8 fps（没被采集时也是 30）→ 源 App 本身 30fps |
| 源窗口 SurfaceFlinger --latency | 33.3ms/帧 |
| 虚拟屏 DisplayInfo | 1600x900 @60Hz（mode 518）— 是 60Hz 但采集内容只有 30 |
| ImageReader 回调间隔 | 33.3ms 稳定 |

→ MediaProjection 单窗口采集给 30fps；源窗口 hghubx 本身也只画 30fps。
  所以「60fps」只能靠插帧。

## 已做的优化
1. depth 推理从 image callback 主线程挪到独立 HandlerThread（原来同步推理 ~50ms/次拖到 25-29fps）
   → fps 回到 30.0 满帧。
2. ImageReader 回调、depth 推理各自独立 HandlerThread。
3. 渲染改 RENDERMODE_CONTINUOUSLY（90Hz vsync，draws≈90/s），
   shader 用 prevTex + tex 按 alpha 交叉混合（alpha = 距上次新帧的 elapsed/33.3ms）
   → 30fps 采集 → 90Hz 输出（等同插帧到 60+）。
4. 深度图照旧只在 30fps 新帧时更新（~8fps 推理）。深度图与插帧画面在同一 UV 下合成。

## 插帧说明
是「前后帧线性交叉混合」（frame blending），不是运动补偿光流。
快速运动镜头可能有轻微重影/模糊；静态画面无感。
若要有光流插帧（MEMC）需要另外的模型，本机没跑。

## 2026-12-16 后续：改用 smoothmotion-core (SVP 式运动补偿插帧)

- GitHub 找的方案：https://github.com/Ivorisnoob/smoothmotion-android (Apache-2.0, Kotlin)
  - smoothmotion-core 的 ComputeMotionEngine：GLES 3.2 compute shader 的 SVP 式 motion compensation
    (luma 金字塔块匹配 -> 3x3 vector median -> FIELD/PREP/SCENE -> PHASE/COVER/RENDER)
  - 直接用它 (不依赖 Media3)：GlFrame(texId,fboId,w,h) + build/configure/prepareReference/estimate/promoteCurrent/compose
- 接入要点：
  - settings.gradle 加 jitpack；app/libs/smoothmotion-core-0.1.0-fixed.aar (本地补丁版) + kotlin-stdlib 2.2.10
  - 原版 AAR 在 Adreno 740 上 SEARCH compute shader 编译失败 (GL 报 0/空日志)：
    根因是 int best = int(sBest & 1023u); 的 best 无上界 -> 后面 sSad[best] 越界，驱动编译报错。
    补丁：该行改成 int best = int(sBest & 1023u) % count;（改 class 常量池 UTF8 长度 +2 字节）。
  - GLSurfaceView 需要 ES 3.2 上下文 -> setEGLContextFactory 用 EGL_CONTEXT_CLIENT_VERSION=3 + MINOR=2。
  - 调用时序：新帧 -> 首帧 prepareReference(tex)；之后 estimate(tex) 再 promoteCurrent()；
    每 tick compose(prevTex, tex, motionOutTex, phase, 0.333f) 得到插值帧，主 shader interpTex 采样。
  - phase = (now - curFrameNs) / (curFrameNs - prevFrameNs)（每 tick 在 0..1 走）。
- 实测：motion 6.9~7.4ms/draw，draws 180/2s（90Hz），采集仍 30fps。日志 STAT 的 motion= 字段。
- 画面：黑块是竖屏视频黑边（用户确认），非 bug。
- 图标：res/drawable/ic_launcher.png (512, 双眼 SBS + 3D), label=3D立体窗口,
  LAUNCHER 入口改为 StereoMirrorActivity (activity 加回 MAIN/LAUNCHER intent-filter)。

## 2026-12-17 晚：Moonlight XR 优化落地（未实测，adb 设备离线）

来源与数值：moonlight_xr_tuning_notes.md（Gilleece/moonlight-android-xr 源码 + APK 反汇编 + README）。

已改 StereoMirrorActivity.java：
1. 深度时间滤波：depthTau 30ms + rangeTau 150ms + robustRange 2-98% 直方图(512 bins) + clamp.
2. 边缘衰减 8px (0.005) + srcInset 0.5px.
3. PARALLAX_AMOUNT 1.0 -> 0.5 (= Moonlight Balanced 0.6% frame width).
4. GPU：zipdepth_512x288_fp16 on LiteRT GPU delegate（setPrecisionLossAllowed(true)，
   INFERENCE_PREFERENCE_SUSTAINED_SPEED，setSerializationParams kernel cache），失败自动回退 256 int8 CPU。
   DEPTH_W/H 512x288（原来 256x256）。
5. 深度率按时间判 due：GPU 20/s（DEPTH_RATE_GPU），CPU fallback 8/s。
6. 双 pair 缓冲：depthPairs[2] (in/out ByteBuffers)，image callback 里 submitDepth；
   两 pair 都忙就跳这一帧，不等待；不再用 depthBusy。
7. occlusion gather（Moonlight OFFSET_FRAGMENT_SRC 原样移植）：
   - 512x288 的 offset map（RG=左右眼 offset，/2reach+0.5），depth 更新后 renderOffsetMap()。
   - warp：用 offset 得 x，再 2 次牛顿迭代（disp=−k*edge, e=(x−base.x)+disp*(d0−0.5),
     slope=1+disp*(dp−dm)/2h, clamp 0.25, 步长 ±4h）。
   - useOcclusion 为 0（offsetOk false）时回退到原 2 次定点公式。
   - dispTexels = 0.012*PARALLAX_AMOUNT*lowResW = 0.006*512 = 3.07 texel；reach=ceil(|d|*0.5)+2=4。
   注意：lowResW=DEPTH_W=512（Moonlight 用 videoWidth/4，用 depth 分辨率等效）。
   - u_dispTexels 常量在 warp 里用 0.012*PARALLAX_AMOUNT*lowResW；lowResWidth/frameWidth 传 uniform。
8. onDestroy 关 gpuDelegate。
编译：BUILD SUCCESSFUL（assembleDebug）。
待做（设备上线后）：装 APK 看 STAT 的 depth/motion/draw；确认 GPU delegate 初始化日志；
若 GPU 抢不过来则先降 depth rate（Moonlight governor 思路）。

## 2026-12-17 23:20-23:35 设备上线后实测（Quest 3，adb 2G0YC1ZG3P06MX）

安装 app-debug.apk → am start → 授权 → 跑起来。
实测 STAT（稳定态）：
- fps=30.0（采集端上限），draws≈160/2s，dps≈20.0-21.6（20/s 达成）
- dinfer≈18.5-19.8ms（512x288 fp16 GPU delegate）
- occ=1（occlusion gather 生效）
- draw≈10.6-11.3ms（与改前 ~11.0 持平 → offset pass 没多花时间）
- motion≈7.4-8.3ms（与改前 ~7.7 持平）
- cb=3.9-4.1ms

期间发现并修掉的问题：
1) 20/s 被 30fps 帧量化成 ~15/s（dps 12-16）：submitDepth 原来是 now < nextDepthDueNs 就 return，
   帧只有 33.3ms 间隔，50ms 周期只能每 2-3 帧命中 → 改成 tolerance 16ms（一帧的一半）后 dps 20-22。
2) 首版逐 dx 读 out.getFloat() 循环很慢：runDepth 线程实测 total 68-93ms（scale=2.3-3.4, fill=21-29,
   read=28-35, range=16-25）→ 改成 FloatBuffer bulk get/put + float[] 一次预算 + robustRange 步长4采样（4x faster）
   → total 28-36ms（fill 0.6-0.8, read 20-27, range 4-6）。
3) 前几秒 GPU delegate 预热期偶尔 draw=71ms / draws=0 窗口（1-2 次，之后消失）。
4) 早先的 depthTau 30ms/rangeTau 150ms 在 512x288 上正常（lo/hi 值 ~0.008-0.15）。

未验证的主观项：occ 边缘效果（截图看无异常）、A/B 画面质量对比。
