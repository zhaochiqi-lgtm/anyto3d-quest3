# 第三方许可 / 致谢

本项目的深度参数与 shader 思路借鉴自 Moonlight XR（Gilleece/moonlight-android-xr）。
ZipDepth、EdgePad 深度模型以 MIT 许可发布。

- ZipDepth — MIT, Copyright (c) 2026 Fabio Tosi — https://github.com/fabiotosi92/ZipDepth
- EdgePad — MIT, The Nightfall authors (tB0nE) — https://github.com/tB0nE/nightfall
  （模型资产取自 Moonlight XR 0.5 发布包中的 `edgepad_512x288_fp16.tflite`）
- Moonlight XR — https://github.com/Gilleece/moonlight-android-xr（深度时间滤波、separation/convergence、
  occlusion gather、guided upsample 等参数与 GLSL 参考）
- MNN — Apache-2.0, Alibaba — https://github.com/alibaba/MNN（CPU 深度回退运行时，预编译 Android 库 libMNN.so / libc++_shared.so）
- smoothmotion-core (smoothmotion-android) — Apache-2.0, Ivorisnoob —
  https://github.com/Ivorisnoob/smoothmotion-android（本地补丁：SEARCH shader 越界修复）
- TensorFlow Lite / LiteRT — Apache-2.0
- Meta Horizon OS SDK (metavr-os-jsdk) — Meta Platforms
