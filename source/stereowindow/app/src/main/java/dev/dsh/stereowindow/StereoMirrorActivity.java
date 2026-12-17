package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.graphics.Bitmap;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.opengl.EGL14;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import android.opengl.GLUtils;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.widget.FrameLayout;

import java.nio.ByteBuffer;

import io.github.ivorisnoob.smoothmotion.core.ComputeMotionEngine;
import io.github.ivorisnoob.smoothmotion.core.GlFrame;

/**
 * Approach A prototype: MediaProjection captures the Quest main display (whatever
 * 2D app is showing), we re-render it as a side-by-side buffer in a normal
 * SurfaceView, and SurfaceViewExt.setStereoComposition() lets the Quest compositor
 * split it per eye.
 *
 * 3D: depth comes from the zipdepth TFLite model bundled with Moonlight XR (same model
 * PiliPlus-VR uses); the fragment shader warps each eye's sample by depth (formula
 * from 3dshichuang Renderer.kt).
 */
public class StereoMirrorActivity extends Activity {
    private static final String TAG = "StereoMirror";
    private static final int REQ = 2001;
    private static final int CAP_W = 1600, CAP_H = 900;

    // depth model: zipdepth_512x288_fp16.tflite on the LiteRT GPU delegate (moonlight XR's Quest 3
    // route): in [1,288,512,3] float32 0..1, out [1,288,512] float32. CPU fallback: 256 int8.
    private static int DEPTH_W = 512, DEPTH_H = 288;
    private static final int DEPTH_RATE_GPU = 20;   // maps/s (moonlight DEPTH_RATE_DEFAULT)
    private static final int DEPTH_RATE_CPU = 8;
    private boolean depthOnGpu = false;
    private org.tensorflow.lite.gpu.GpuDelegate gpuDelegate;
    private volatile long depthPeriodNs = 1_000_000_000L / DEPTH_RATE_GPU;
    // Moonlight XR tuned constants (see moonlight_xr_tuning_notes.md)
    // 1.0 == 1.2% total disparity; 0.5 == Moonlight's "Balanced" default (0.6%)
    private static final float PARALLAX_AMOUNT = 0.5f;
    private static final int DEPTH_TAU_MS = 30;      // per-texel temporal smoothing of the raw model output
    private static final int RANGE_TAU_MS = 150;     // smoothing of the depth normalisation range
    private static final float EDGE_FADE_PX = 8f;    // shift fades out over this many pixels at each side
    private static final float SRC_INSET_PX = 0.5f;  // keep the shifted sample half a pixel inside the frame
    private static final boolean DEPTH_ENABLED = true;

    private GLSurfaceView view;
    private Renderer renderer;
    private MediaProjection projection;
    private VirtualDisplay vd;
    private ImageReader reader;
    private volatile Bitmap pendingBitmap;
    private volatile long pendingTime = 0;
    private volatile long prevTime = 0;
    private volatile float blendAlpha = 0.5f;   // 0.5..1.0: mix(prev,cur,alpha)
    private int frames;

    private org.tensorflow.lite.Interpreter depthInterp;
    private volatile byte[] depthBytes;   // DEPTH_W*DEPTH_H, 0..255 = 0..1 depth
    private volatile long depthAt = 0;
    // Moonlight XR double-buffered depth pairs: the image callback fills a free pair and posts it;
    // if both pairs are busy that frame is skipped instead of waiting for the model.
    private static final class DepthPair {
        ByteBuffer in; ByteBuffer out; float[] raw;
        java.nio.FloatBuffer inF; java.nio.FloatBuffer outF;
    }
    private volatile DepthPair[] depthPairs;
    private final boolean[] depthPairBusy = new boolean[2];
    private long nextDepthDueNs = 0;
    private Bitmap depthScaled;
    private int[] depthPx;
    private float[] depthInFloats;
    // Moonlight XR style temporal filters (alpha = 1 - exp(-dt/tau), in real time)
    private float[] depthTau = null;   // 256*256, temporally averaged raw model output
    private boolean depthTauValid = false;
    private long depthTauNs = 0;
    private float rangeLo = 0f, rangeHi = 1f;
    private boolean rangeValid = false;
    private long rangeNs = 0;

    // dedicated threads: ImageReader callback + depth inference don't run on the UI thread
    private android.os.HandlerThread imageThread, depthThread;
    private android.os.Handler imageHandler, depthHandler;
    private long lastCbNs = 0;

    // ---- perf instrumentation ----
    private long statAt = System.currentTimeMillis();
    private int statFrames, statDraws;
    private volatile int statDepthRuns;
    private volatile long statDepthInferNs;
    private int depthLogSeq = 0;
    private long statCbNs, statDepthNs, statDrawNs, statMotionNs;
    private long cbStartNs;
    private volatile long drawStartNs;

    /** GLSurfaceView that turns on Horizon OS stereo surface composition. */
    static class StereoGLView extends GLSurfaceView {
        StereoGLView(Context context) { super(context); }

        @Override
        public void surfaceCreated(android.view.SurfaceHolder holder) {
            try {
                int api = metavr.os.Build.Version.getApiVersion();
                if (api >= 207) {
                    metavr.view.SurfaceViewExt.setStereoComposition(
                            this, metavr.view.SurfaceControlExt.STEREO_COMPOSITION_SIDE_BY_SIDE);
                    Log.i(TAG, "setStereoComposition SIDE_BY_SIDE api=" + api);
                }
            } catch (Throwable t) { Log.e(TAG, "setStereoComposition", t); }
            super.surfaceCreated(holder);
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        FrameLayout root = new FrameLayout(this);
        view = new StereoGLView(this);
        view.setEGLContextClientVersion(3);
        // ES 3.2 context (GLSurfaceView only asks for the major version) for the compute-shader motion engine
        view.setEGLContextFactory(new GLSurfaceView.EGLContextFactory() {
            @Override public javax.microedition.khronos.egl.EGLContext createContext(
                    javax.microedition.khronos.egl.EGL10 egl,
                    javax.microedition.khronos.egl.EGLDisplay display,
                    javax.microedition.khronos.egl.EGLConfig config) {
                int[] attrib = {0x3098, 3, 0x30FB, 2, javax.microedition.khronos.egl.EGL10.EGL_NONE};
                javax.microedition.khronos.egl.EGLContext c = egl.eglCreateContext(
                        display, config, javax.microedition.khronos.egl.EGL10.EGL_NO_CONTEXT, attrib);
                Log.i(TAG, "EGLContext ES3.2 -> " + (c != null ? "ok" : ("err " + egl.eglGetError())));
                return c;
            }
            @Override public void destroyContext(javax.microedition.khronos.egl.EGL10 egl,
                    javax.microedition.khronos.egl.EGLDisplay display,
                    javax.microedition.khronos.egl.EGLContext context) {
                egl.eglDestroyContext(display, context);
            }
        });
        view.setRenderer(renderer = new Renderer());
        view.setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
        root.addView(view, new FrameLayout.LayoutParams(-1, -1));
        setContentView(root);

        MediaProjectionManager mpm =
                (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
        // Android 14: user-choice config lets the user pick "a single app" in the consent dialog.
        startActivityForResult(
                mpm.createScreenCaptureIntent(
                        android.media.projection.MediaProjectionConfig.createConfigForUserChoice()),
                REQ);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ) return;
        if (resultCode != RESULT_OK || data == null) { Log.w(TAG, "capture denied"); return; }
        final int code = resultCode;
        final Intent intentData = data;
        startForegroundService(new Intent(this, CaptureFgService.class));
        new Handler(Looper.getMainLooper()).postDelayed(() -> start(code, intentData), 1200);
    }

    private void start(int code, Intent data) {
        MediaProjectionManager mpm =
                (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
        projection = mpm.getMediaProjection(code, data);
        projection.registerCallback(new MediaProjection.Callback() {
            @Override public void onStop() { Log.i(TAG, "projection stopped"); }
        }, new Handler(Looper.getMainLooper()));

        reader = ImageReader.newInstance(CAP_W, CAP_H, android.graphics.PixelFormat.RGBA_8888, 8);
        try {
            reader.getSurface().setFrameRate(60f,
                    android.view.Surface.FRAME_RATE_COMPATIBILITY_FIXED_SOURCE,
                    android.view.Surface.CHANGE_FRAME_RATE_ALWAYS);
            Log.i(TAG, "reader surface setFrameRate 60 FIXED_SOURCE");
        } catch (Throwable t) { Log.w(TAG, "setFrameRate failed: " + t); }
        imageThread = new android.os.HandlerThread("smImage");
        imageThread.start();
        imageHandler = new android.os.Handler(imageThread.getLooper());
        depthThread = new android.os.HandlerThread("smDepth");
        depthThread.start();
        depthHandler = new android.os.Handler(depthThread.getLooper());
        reader.setOnImageAvailableListener(r -> {
            Image img = null;
            try {
                img = r.acquireLatestImage();
                if (img == null) return;
                long t0 = System.nanoTime();
                frames++;
                if (frames <= 30 || frames % 100 == 0) {
                    Log.i(TAG, "cb#" + frames + " dt=" + (t0 - lastCbNs) / 1_000_000.0 + "ms");
                }
                lastCbNs = t0;
                Image.Plane plane = img.getPlanes()[0];
                int rowStride = plane.getRowStride(), pixelStride = plane.getPixelStride();
                int cw = img.getWidth(), ch = img.getHeight();
                Bitmap bmp = Bitmap.createBitmap(cw, ch, Bitmap.Config.ARGB_8888);
                ByteBuffer cb = plane.getBuffer(); cb.rewind();
                if (rowStride == cw * 4 && pixelStride == 4) bmp.copyPixelsFromBuffer(cb);
                else {
                    int[] row = new int[cw];
                    for (int y = 0; y < ch; y++) {
                        cb.position(y * rowStride);
                        cb.asIntBuffer().get(row, 0, cw);
                        bmp.setPixels(row, 0, cw, 0, y, cw, 1);
                    }
                }
                pendingBitmap = bmp;
                prevTime = pendingTime;
                pendingTime = System.currentTimeMillis();
                if (frames % 60 == 0) Log.i(TAG, "frames=" + frames);
                view.requestRender();
                long t1 = System.nanoTime();
                // hand depth inference to its own thread: time-based 20/s, double-buffered pairs
                if (DEPTH_ENABLED) submitDepth(bmp);
                long t2 = System.nanoTime();
                statCbNs += t1 - t0;
                statDepthNs += t2 - t1;
                statFrames++;
                statLog();
            } catch (Throwable t) { Log.e(TAG, "img", t); }
            finally { if (img != null) img.close(); }
        }, imageHandler);

        for (java.lang.reflect.Method m : MediaProjection.class.getMethods()) {
            Log.i(TAG, "MediaProjection method: " + m);
        }
        try {
            java.lang.reflect.Method cvd = MediaProjection.class.getMethod("createVirtualDisplay",
                    android.hardware.display.VirtualDisplayConfig.class,
                    android.hardware.display.VirtualDisplay.Callback.class,
                    android.os.Handler.class);
            Log.i(TAG, "found createVirtualDisplay(VirtualDisplayConfig)");
        } catch (Throwable t) { Log.w(TAG, "no VirtualDisplayConfig overload: " + t); }
        vd = projection.createVirtualDisplay("stereomirror", CAP_W, CAP_H, 240,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR
                        | DisplayManager.VIRTUAL_DISPLAY_FLAG_PRESENTATION,
                reader.getSurface(), null, null);
        Log.i(TAG, "vd created=" + (vd != null));
        Log.i(TAG, "mirroring " + CAP_W + "x" + CAP_H);
        initDepth();
    }

    private void statLog() {
        long now = System.currentTimeMillis();
        if (now - statAt < 2000) return;
        int f = statFrames, d = statDraws;
        String s = String.format("STAT %.1fs frames=%d fps=%.1f draws=%d "
                        + "dps=%.1f dinfer=%.1fms occ=%d cb=%.2fms depth=%.2fms draw=%.2fms motion=%.2fms",
                (now - statAt) / 1000.0, f, f * 1000.0 / (now - statAt), d,
                statDepthRuns * 1000.0 / (now - statAt),
                statDepthRuns == 0 ? 0 : statDepthInferNs / 1e6 / statDepthRuns,
                renderer != null && renderer.isOcclusionOn() ? 1 : 0,
                f == 0 ? 0 : statCbNs / 1e6 / f,
                f == 0 ? 0 : statDepthNs / 1e6 / f,
                d == 0 ? 0 : statDrawNs / 1e6 / d,
                d == 0 ? 0 : statMotionNs / 1e6 / d);
        Log.i(TAG, s);
        statAt = now; statFrames = 0; statDraws = 0; statDepthRuns = 0; statDepthInferNs = 0;
        statCbNs = 0; statDepthNs = 0; statDrawNs = 0;
        statMotionNs = 0;
    }

    // ---- depth: zipdepth TFLite (moonlight XR model) ----
    private void initDepth() {
        // Quest 3 route (moonlight XR): zipdepth_512x288_fp16 on the LiteRT GPU delegate.
        try {
            java.nio.MappedByteBuffer mb = mapAsset("zipdepth_512x288_fp16.tflite");
            org.tensorflow.lite.Interpreter.Options opts =
                    new org.tensorflow.lite.Interpreter.Options();
            try {
                org.tensorflow.lite.gpu.GpuDelegateFactory.Options gpu =
                        new org.tensorflow.lite.gpu.GpuDelegateFactory.Options()
                                .setPrecisionLossAllowed(true)
                                .setInferencePreference(
                                        org.tensorflow.lite.gpu.GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED);
                try {
                    java.io.File cache = new java.io.File(getCacheDir(), "depth_gpu_cache");
                    if (!cache.isDirectory()) cache.mkdirs();
                    gpu.setSerializationParams(cache.getAbsolutePath(), "zipdepth512-" + mb.capacity());
                } catch (Throwable ig) { Log.w(TAG, "gpu cache params: " + ig); }
                gpuDelegate = new org.tensorflow.lite.gpu.GpuDelegate(gpu);
                opts.addDelegate(gpuDelegate);
                depthInterp = new org.tensorflow.lite.Interpreter(mb, opts);
                depthOnGpu = true;
                DEPTH_W = 512; DEPTH_H = 288;
                Log.i(TAG, "depth 512x288 GPU delegate ok, in="
                        + java.util.Arrays.toString(depthInterp.getInputTensor(0).shape()));
            } catch (Throwable tg) {
                Log.e(TAG, "GPU delegate 512 failed, falling back to 256 CPU", tg);
                try { if (gpuDelegate != null) gpuDelegate.close(); } catch (Throwable ignored) {}
                gpuDelegate = null;
                opts = new org.tensorflow.lite.Interpreter.Options().setNumThreads(2);
                depthInterp = new org.tensorflow.lite.Interpreter(mapAsset("zipdepth_256_int8dr.tflite"), opts);
                DEPTH_W = 256; DEPTH_H = 256;
                depthOnGpu = false;
            }
        } catch (Throwable t) {
            Log.e(TAG, "depth init failed", t);
            return;
        }
        if (depthOnGpu) depthPeriodNs = 1_000_000_000L / DEPTH_RATE_GPU;
        else depthPeriodNs = 1_000_000_000L / DEPTH_RATE_CPU;
        int n = DEPTH_W * DEPTH_H;
        depthPairs = new DepthPair[2];
        for (int i = 0; i < 2; i++) {
            DepthPair p = new DepthPair();
            p.in = ByteBuffer.allocateDirect(n * 3 * 4).order(java.nio.ByteOrder.nativeOrder());
            p.out = ByteBuffer.allocateDirect(n * 4).order(java.nio.ByteOrder.nativeOrder());
            p.raw = new float[n];
            p.inF = p.in.asFloatBuffer();
            p.outF = p.out.asFloatBuffer();
            depthPairs[i] = p;
        }
        depthPx = new int[n];
        depthInFloats = new float[n * 3];
        depthScaled = Bitmap.createBitmap(DEPTH_W, DEPTH_H, Bitmap.Config.ARGB_8888);
    }

    private java.nio.MappedByteBuffer mapAsset(String asset) throws Exception {
        android.content.res.AssetFileDescriptor afd = getAssets().openFd(asset);
        java.io.FileInputStream fis = new java.io.FileInputStream(afd.getFileDescriptor());
        java.nio.MappedByteBuffer mb = fis.getChannel().map(
                java.nio.channels.FileChannel.MapMode.READ_ONLY,
                afd.getStartOffset(), afd.getDeclaredLength());
        afd.close();
        return mb;
    }

    /** Called from the image callback: time-based 20/s, take a free pair or skip this frame. */
    private void submitDepth(Bitmap bmp) {
        if (depthPairs == null) return;
        long now = System.nanoTime();
        // capture runs at 30 fps (33.3 ms), the 20/s period is 50 ms: accept when the frame is
        // within half a frame of the due time, or the rate quantises down to 15/s
        if (now < nextDepthDueNs - 16_000_000L) return;
        int slot = -1;
        synchronized (depthPairBusy) {
            for (int i = 0; i < 2; i++) if (!depthPairBusy[i]) { slot = i; break; }
            if (slot < 0) return;              // both pairs in flight: skip, never wait
            depthPairBusy[slot] = true;
        }
        nextDepthDueNs = now + depthPeriodNs;
        final int s = slot;
        depthHandler.post(() -> {
            try { runDepth(bmp, depthPairs[s]); }
            finally { synchronized (depthPairBusy) { depthPairBusy[s] = false; } }
        });
    }

    /** Run the depth model on the latest captured bitmap (downscaled to DEPTH_W x DEPTH_H). */
    private void runDepth(Bitmap bmp, DepthPair pair) {
        if (depthInterp == null) return;
        try {
            long tp0 = System.nanoTime();
            int n = DEPTH_W * DEPTH_H;
            if (depthScaled == null) depthScaled = Bitmap.createBitmap(DEPTH_W, DEPTH_H, Bitmap.Config.ARGB_8888);
            android.graphics.Canvas c = new android.graphics.Canvas(depthScaled);
            android.graphics.Paint pt = new android.graphics.Paint();
            pt.setFilterBitmap(true);
            c.drawBitmap(bmp, null, new android.graphics.Rect(0, 0, DEPTH_W, DEPTH_H), pt);
            int[] px = depthPx;
            depthScaled.getPixels(px, 0, DEPTH_W, 0, 0, DEPTH_W, DEPTH_H);
            long tp1 = System.nanoTime();
            ByteBuffer in = pair.in; in.rewind();
            float[] ff = depthInFloats;
            for (int i = 0, j = 0; i < n; i++) {
                int v = px[i];
                ff[j++] = ((v >> 16) & 0xFF) * (1f / 255f);
                ff[j++] = ((v >> 8) & 0xFF) * (1f / 255f);
                ff[j++] = (v & 0xFF) * (1f / 255f);
            }
            pair.inF.clear(); pair.inF.put(ff); in.rewind();
            long tp2 = System.nanoTime();
            ByteBuffer out = pair.out; out.rewind();
            long tInfer0 = System.nanoTime();
            depthInterp.run(in, out);
            statDepthInferNs += System.nanoTime() - tInfer0;
            float[] raw = pair.raw;
            pair.outF.clear(); pair.outF.get(raw); out.rewind();
            long tp3 = System.nanoTime();

            // Moonlight XR temporal filter: per-texel average, tau = 30 ms (real time)
            long nowNs = System.nanoTime();
            if (depthTau == null) depthTau = new float[n];
            if (!depthTauValid) {
                System.arraycopy(raw, 0, depthTau, 0, n);
                depthTauValid = true;
            } else {
                float dt = Math.max(0f, (nowNs - depthTauNs) / 1e9f);
                float a = 1f - (float) Math.exp(-dt / (DEPTH_TAU_MS / 1000f));
                for (int i = 0; i < n; i++) depthTau[i] += a * (raw[i] - depthTau[i]);
            }
            depthTauNs = nowNs;
            long tp4 = System.nanoTime();

            // robust range: 2nd..98th percentile via histogram (not min/max), smoothed tau=150 ms
            float[] loHi = robustRange(depthTau);
            float lo = loHi[0], hi = loHi[1];
            if (!rangeValid) { rangeLo = lo; rangeHi = hi; rangeValid = true; }
            else {
                float dt = Math.max(0f, (nowNs - rangeNs) / 1e9f);
                float a = 1f - (float) Math.exp(-dt / (RANGE_TAU_MS / 1000f));
                rangeLo += a * (lo - rangeLo);
                rangeHi += a * (hi - rangeHi);
            }
            rangeNs = nowNs;
            float span = Math.max(1e-6f, rangeHi - rangeLo);
            long tp5 = System.nanoTime();

            byte[] d = new byte[n];
            for (int i = 0; i < n; i++) {
                float f = (depthTau[i] - rangeLo) / span;
                if (f < 0f) f = 0f; else if (f > 1f) f = 1f;
                d[i] = (byte) (int) (f * 255f);
            }
            depthBytes = d;
            depthAt = System.currentTimeMillis();
            statDepthRuns++;
            if (++depthLogSeq % 40 == 0) {
                Log.i(TAG, String.format("timing scale=%.1f fill=%.1f read=%.1f tau=%.1f range=%.1f norm=%.1f total=%.1f ms",
                        (tp1 - tp0) / 1e6, (tp2 - tp1) / 1e6, (tp3 - tp2) / 1e6,
                        (tp4 - tp3) / 1e6, (tp5 - tp4) / 1e6,
                        (System.nanoTime() - tp5) / 1e6, (System.nanoTime() - tp0) / 1e6));
            }
            Log.i(TAG, "depth " + DEPTH_W + "x" + DEPTH_H + " lo=" + rangeLo + " hi=" + rangeHi);
        } catch (Throwable t) {
            Log.e(TAG, "depth run", t);
        }
    }

    /** 2nd/98th percentile of the model output via a 512-bin histogram (Moonlight robustRange). */
    private static float[] robustRange(float[] v) {
        float lo = Float.MAX_VALUE, hi = -Float.MAX_VALUE;
        int finite = 0;
        // every 4th texel is plenty for a percentile (36,864 samples of 147,456) and 4x faster
        for (int i = 0; i < v.length; i += 4) {
            float x = v[i];
            if (!Float.isFinite(x)) continue;
            if (x < lo) lo = x;
            if (x > hi) hi = x;
            finite++;
        }
        if (finite == 0) return new float[]{0f, 1f};
        if (hi <= lo) return new float[]{lo, lo + 1f};
        final int BINS = 512;
        int[] hist = new int[BINS];
        float scale = BINS / (hi - lo);
        for (int i = 0; i < v.length; i += 4) {
            float x = v[i];
            if (!Float.isFinite(x)) continue;
            int b = (int) ((x - lo) * scale);
            if (b < 0) b = 0;
            if (b >= BINS) b = BINS - 1;
            hist[b]++;
        }
        int loTarget = (int) (finite * 0.02f), hiTarget = (int) (finite * 0.98f);
        int acc = 0, loBin = 0, hiBin = BINS - 1;
        for (int b = 0; b < BINS; b++) { acc += hist[b]; if (acc >= loTarget) { loBin = b; break; } }
        acc = 0;
        for (int b = 0; b < BINS; b++) { acc += hist[b]; if (acc >= hiTarget) { hiBin = b; break; } }
        float outLo = lo + loBin / scale, outHi = lo + (hiBin + 1) / scale;
        if (outHi - outLo < 1e-6f) outHi = outLo + 1e-6f;
        return new float[]{outLo, outHi};
    }

    class Renderer implements GLSurfaceView.Renderer {
        private int program, uEye, uTex, uDepth, uAmount, tex, depthTex, prevTex, uPrevTex, uAlpha;
        private int uInterpTex, uUseMotion;
        // Moonlight XR occlusion-aware gather warp: per-eye offset map (RG channels) + Newton refine
        private int offsetProgram, offsetTex, offsetFbo;
        private int uOffDepth, uOffDisp, uOffConv;
        private int uOffsetMap, uUseOcclusion, uDispTexels, uLowResWidth, uFrameWidth;
        private boolean offsetOk = false;
        private int lowResW = 0, lowResH = 0;
        private int surfaceW, surfaceH;
        private boolean inited;
        private Bitmap lastBitmap;
        private Bitmap prevBitmap;
        private long lastDepthAt;

        // SVP-style GPU motion-compensated interpolation (smoothmotion-core, GLES 3.2)
        private ComputeMotionEngine motion;
        private boolean motionOk = false;
        private boolean pairReady = false;   // estimate() done for this pair
        private boolean motionRefReady = false;
        private int motionOutTex = 0, motionOutFbo = 0;
        private long prevFrameNs = 0, curFrameNs = 0;

        private final String VERT = "#version 300 es\n" +
                "out vec2 uv;\n" +
                "void main(){ vec2 v=vec2((gl_VertexID<<1)&2, gl_VertexID&2); uv=v; gl_Position=vec4(v*2.0-1.0,0.0,1.0); }\n";

        private final String FRAG = "#version 300 es\n" +
                "precision highp float;\n" +
                "uniform sampler2D tex;\n" +
                "uniform sampler2D prevTex;\n" +
                "uniform sampler2D interpTex;\n" +
                "uniform sampler2D depthMap;\n" +
                "uniform sampler2D offsetMap;\n" +
                "uniform float eye;\n" +
                "uniform float amount;\n" +
                "uniform float alpha;\n" +
                "uniform float useMotion;\n" +
                "uniform float useOcclusion;\n" +
                "uniform float dispTexels;\n" +
                "uniform float lowResWidth;\n" +
                "uniform float frameWidth;\n" +
                "in vec2 uv;\n out vec4 color;\n" +
                "void main(){\n" +
                "  // Captured frame is only top-bottom flipped: flip Y only (keep X as is).\n" +
                "  vec2 base = vec2(uv.x, 1.0 - uv.y);\n" +
                "  float k = eye * 0.012 * amount;\n" +
                "  float edge = smoothstep(0.0, 0.005, min(base.x, 1.0 - base.x));\n" +   // EDGE_FADE_PX=8 @1600
                "  float inset = 0.0003125;\n" +                                           // 0.5 px @1600
                "  float x;\n" +
                "  if (useOcclusion > 0.5) {\n" +
                "    // Moonlight XR gather warp: offset map picked the surface (nearest wins),\n" +
                "    // 2 Newton steps against the depth fix the exact position on it.\n" +
                "    float disp = -k * edge;\n" +
                "    float h = 1.0 / frameWidth;\n" +
                "    int reach = int(ceil(abs(dispTexels) * 0.5)) + 2;\n" +
                "    vec2 enc = texture(offsetMap, base).rg;\n" +
                "    float off = (eye < 0.0 ? enc.r : enc.g) - 0.5;\n" +   // our eye is -1 (left) / +1 (right)
                "    x = base.x + edge * off * 2.0 * float(reach) / lowResWidth;\n" +
                "    for (int i = 0; i < 2; i++) {\n" +
                "      float d0 = texture(depthMap, vec2(x, base.y)).r;\n" +
                "      float dm = texture(depthMap, vec2(x - h, base.y)).r;\n" +
                "      float dp = texture(depthMap, vec2(x + h, base.y)).r;\n" +
                "      float e = (x - base.x) + disp * (d0 - 0.5);\n" +
                "      float slope = 1.0 + disp * (dp - dm) / (2.0 * h);\n" +
                "      if (abs(slope) < 0.25) slope = 0.25;\n" +
                "      x -= clamp(e / slope, -4.0 * h, 4.0 * h);\n" +
                "    }\n" +
                "  } else {\n" +
                "    // fallback: shift sample x by eye * k * edge * (depth - 0.5), 2 iterations\n" +
                "    x = base.x;\n" +
                "    for (int i = 0; i < 2; i++) {\n" +
                "      float d = texture(depthMap, vec2(clamp(x, inset, 1.0 - inset), base.y)).r;\n" +
                "      x = base.x + k * edge * (d - 0.5);\n" +
                "    }\n" +
                "  }\n" +
                "  vec2 p = vec2(clamp(x, inset, 1.0 - inset), base.y);\n" +
                "  vec3 c;\n" +
                "  if (useMotion > 0.5) {\n" +
                "    c = texture(interpTex, p).rgb;   // SVP-style motion-compensated frame\n" +
                "  } else {\n" +
                "    c = mix(texture(prevTex, p).rgb, texture(tex, p).rgb, alpha);\n" +
                "  }\n" +
                "  color = vec4(c, 1.0);\n" +
                "}\n";

        // Moonlight XR OFFSET_FRAGMENT_SRC: for each eye, scan the scanline for the
        // nearest surface that lands on this pixel (zero crossing of e(t)=t+disp*(d(t)-conv)),
        // encode the chosen offset in R (left eye) and G (right eye), 0.5 = zero offset.
        private final String OFFSET_FRAG = "#version 300 es\n" +
                "precision highp float;\n" +
                "uniform sampler2D depthMap;\n" +
                "uniform float dispTexels;\n" +
                "uniform float conv;\n" +
                "out vec4 fragColor;\n" +
                "void main(){\n" +
                "  ivec2 sz = textureSize(depthMap, 0);\n" +
                "  int x = int(gl_FragCoord.x);\n" +
                "  int y = int(gl_FragCoord.y);\n" +
                "  int reach = int(ceil(abs(dispTexels) * 0.5)) + 2;\n" +
                "  vec2 result = vec2(0.0);\n" +
                "  for (int eye = 0; eye < 2; eye++) {\n" +
                "    float disp = (eye == 0) ? dispTexels : -dispTexels;\n" +
                "    float here = texelFetch(depthMap, ivec2(x, y), 0).r;\n" +
                "    float bestD = -1.0;\n" +
                "    float bestOff = -disp * (here - conv);\n" +
                "    float pd = texelFetch(depthMap, ivec2(clamp(x - reach, 0, sz.x - 1), y), 0).r;\n" +
                "    float pe = float(-reach) + disp * (pd - conv);\n" +
                "    for (int t = -reach + 1; t <= reach; t++) {\n" +
                "      float cd = texelFetch(depthMap, ivec2(clamp(x + t, 0, sz.x - 1), y), 0).r;\n" +
                "      float ce = float(t) + disp * (cd - conv);\n" +
                "      float sp = ce - pe;\n" +
                "      if (pe * ce <= 0.0 && abs(sp) > 1e-6) {\n" +
                "        float f = clamp(-pe / sp, 0.0, 1.0);\n" +
                "        float rd = pd + f * (cd - pd);\n" +
                "        if (rd > bestD) { bestD = rd; bestOff = float(t - 1) + f; }\n" +
                "      }\n" +
                "      pd = cd; pe = ce;\n" +
                "    }\n" +
                "    result[eye] = bestOff;\n" +
                "  }\n" +
                "  fragColor = vec4(result / (2.0 * float(reach)) + 0.5, 0.0, 1.0);\n" +
                "}\n";

        private int compile(int type, String src) {
            int s = GLES30.glCreateShader(type);
            GLES30.glShaderSource(s, src);
            GLES30.glCompileShader(s);
            int[] ok = new int[1];
            GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0);
            if (ok[0] == 0) throw new RuntimeException(GLES30.glGetShaderInfoLog(s));
            return s;
        }

        @Override public void onSurfaceCreated(javax.microedition.khronos.opengles.GL10 gl,
                                               javax.microedition.khronos.egl.EGLConfig cfg) {
            int vs = compile(GLES30.GL_VERTEX_SHADER, VERT);
            int fs = compile(GLES30.GL_FRAGMENT_SHADER, FRAG);
            program = GLES30.glCreateProgram();
            GLES30.glAttachShader(program, vs); GLES30.glAttachShader(program, fs);
            GLES30.glLinkProgram(program);
            uEye = GLES30.glGetUniformLocation(program, "eye");
            uTex = GLES30.glGetUniformLocation(program, "tex");
            uDepth = GLES30.glGetUniformLocation(program, "depthMap");
            uAmount = GLES30.glGetUniformLocation(program, "amount");
            uPrevTex = GLES30.glGetUniformLocation(program, "prevTex");
            uAlpha = GLES30.glGetUniformLocation(program, "alpha");
            uInterpTex = GLES30.glGetUniformLocation(program, "interpTex");
            uUseMotion = GLES30.glGetUniformLocation(program, "useMotion");
            uOffsetMap = GLES30.glGetUniformLocation(program, "offsetMap");
            uUseOcclusion = GLES30.glGetUniformLocation(program, "useOcclusion");
            uDispTexels = GLES30.glGetUniformLocation(program, "dispTexels");
            uLowResWidth = GLES30.glGetUniformLocation(program, "lowResWidth");
            uFrameWidth = GLES30.glGetUniformLocation(program, "frameWidth");
            int[] t = new int[1]; GLES30.glGenTextures(1, t, 0); tex = t[0];
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
            // previous-frame texture for temporal interpolation (30->60fps)
            GLES30.glGenTextures(1, t, 0); prevTex = t[0];
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, prevTex);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
            // depth texture: 256x256 grayscale
            GLES30.glGenTextures(1, t, 0); depthTex = t[0];
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, depthTex);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
            GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
            inited = true;

            // ---- Moonlight XR occlusion offset map: program only; textures made after initDepth ----
            try {
                int ovs = compile(GLES30.GL_VERTEX_SHADER, VERT);
                int ofs = compile(GLES30.GL_FRAGMENT_SHADER, OFFSET_FRAG);
                offsetProgram = GLES30.glCreateProgram();
                GLES30.glAttachShader(offsetProgram, ovs); GLES30.glAttachShader(offsetProgram, ofs);
                GLES30.glLinkProgram(offsetProgram);
                uOffDepth = GLES30.glGetUniformLocation(offsetProgram, "depthMap");
                uOffDisp = GLES30.glGetUniformLocation(offsetProgram, "dispTexels");
                uOffConv = GLES30.glGetUniformLocation(offsetProgram, "conv");
                offsetOk = true;
            } catch (Throwable th) {
                offsetOk = false;
                Log.e(TAG, "offset map build failed", th);
            }

            // ---- SVP-style motion-compensated interpolation engine (smoothmotion-core) ----
            try {
                motion = new ComputeMotionEngine();
                motion.build();
                motion.configure(CAP_W, CAP_H);
                int[] mo = new int[1]; GLES30.glGenTextures(1, mo, 0); motionOutTex = mo[0];
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, motionOutTex);
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, CAP_W, CAP_H, 0,
                        GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null);
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
                int[] mf = new int[1]; GLES30.glGenFramebuffers(1, mf, 0); motionOutFbo = mf[0];
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, motionOutFbo);
                GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                        GLES30.GL_TEXTURE_2D, motionOutTex, 0);
                int st = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER);
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
                motionOk = (st == GLES30.GL_FRAMEBUFFER_COMPLETE);
                Log.i(TAG, "motion engine built ok=" + motionOk + " fbo=" + st);
            } catch (Throwable th) {
                motionOk = false;
                Log.e(TAG, "motion engine build failed", th);
            }
        }

        @Override public void onSurfaceChanged(javax.microedition.khronos.opengles.GL10 gl,
                                               int width, int height) {
            int[] size = new int[1];
            android.opengl.EGLDisplay d = EGL14.eglGetCurrentDisplay();
            android.opengl.EGLSurface s = EGL14.eglGetCurrentSurface(EGL14.EGL_DRAW);
            surfaceW = EGL14.eglQuerySurface(d, s, EGL14.EGL_WIDTH, size, 0) && size[0] > 0 ? size[0] : width;
            surfaceH = EGL14.eglQuerySurface(d, s, EGL14.EGL_HEIGHT, size, 0) && size[0] > 0 ? size[0] : height;
            Log.i(TAG, "surfaceChanged cb=" + width + "x" + height + " egl=" + surfaceW + "x" + surfaceH);
            GLES30.glViewport(0, 0, surfaceW, surfaceH);
        }

        @Override public void onDrawFrame(javax.microedition.khronos.opengles.GL10 gl) {
            long tDraw0 = System.nanoTime();
            Bitmap bmp = pendingBitmap;
            if (!inited || surfaceW < 2) return;
            if (bmp != null && bmp != lastBitmap) {
                // shift: previous current -> prevTex, new -> tex
                if (lastBitmap != null) {
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, prevTex);
                    GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, lastBitmap, 0);
                    prevBitmap = lastBitmap;
                }
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex);
                GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0);
                lastBitmap = bmp;

                // SVP-style motion estimation for the new pair (prev -> cur)
                prevFrameNs = curFrameNs;
                curFrameNs = System.nanoTime();
                if (motionOk) {
                    try {
                        GlFrame curGl = new GlFrame(tex, 0, CAP_W, CAP_H);
                        if (!motionRefReady) {
                            motion.prepareReference(curGl);
                            motionRefReady = true;
                        } else {
                            motion.estimate(curGl);
                            motion.promoteCurrent();   // this frame becomes next pair's reference pyramid
                            pairReady = true;
                        }
                    } catch (Throwable t) {
                        motionOk = false; pairReady = false;
                        Log.e(TAG, "motion engine failed", t);
                    }
                }
            }
            byte[] db = depthBytes;
            if (db != null && depthAt != lastDepthAt) {
                lastDepthAt = depthAt;
                ByteBuffer buf = ByteBuffer.allocateDirect(DEPTH_W * DEPTH_H);
                buf.put(db); buf.rewind();
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, depthTex);
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_LUMINANCE,
                        DEPTH_W, DEPTH_H, 0, GLES30.GL_LUMINANCE, GLES30.GL_UNSIGNED_BYTE, buf);
                if (offsetOk) renderOffsetMap();
            }
            // 30fps capture -> 60/90Hz smooth output: alpha = elapsed / captured-frame interval
            float alpha = 1f;
            if (prevBitmap != null && pendingTime > 0) {
                float t = (System.currentTimeMillis() - pendingTime) / 33.3f;
                alpha = t >= 1f ? 1f : Math.max(0f, t);
            }

            // ---- SVP-style motion-compensated in-between frame for this tick ----
            boolean useMotion = false;
            long tMotion0 = System.nanoTime();
            if (motionOk && pairReady && prevBitmap != null && curFrameNs > prevFrameNs) {
                try {
                    float span = (curFrameNs - prevFrameNs) / 1e6f;
                    float phase = (System.nanoTime() - curFrameNs) / 1e6f / Math.max(1f, span);
                    if (phase < 0f) phase = 0f; else if (phase > 1f) phase = 1f;
                    motion.compose(new GlFrame(prevTex, 0, CAP_W, CAP_H),
                            new GlFrame(tex, 0, CAP_W, CAP_H),
                            new GlFrame(motionOutTex, motionOutFbo, CAP_W, CAP_H),
                            phase, 0.333f);
                    useMotion = true;
                } catch (Throwable t) {
                    motionOk = false; pairReady = false;
                    Log.e(TAG, "motion compose failed", t);
                }
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
            }
            statMotionNs += System.nanoTime() - tMotion0;

            GLES30.glViewport(0, 0, surfaceW, surfaceH);
            GLES30.glClearColor(0, 0, 0, 1); GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glUseProgram(program);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex);
            GLES30.glUniform1i(uTex, 0);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE1);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, depthTex);
            GLES30.glUniform1i(uDepth, 1);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE2);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, prevTex);
            GLES30.glUniform1i(uPrevTex, 2);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE3);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, motionOutTex);
            GLES30.glUniform1i(uInterpTex, 3);
            GLES30.glUniform1f(uUseMotion, useMotion ? 1f : 0f);
            GLES30.glUniform1f(uAlpha, alpha);
            GLES30.glUniform1f(uAmount, PARALLAX_AMOUNT);
            boolean useOcclusion = offsetOk && lowResW > 0;
            GLES30.glActiveTexture(GLES30.GL_TEXTURE4);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, offsetTex);
            GLES30.glUniform1i(uOffsetMap, 4);
            GLES30.glUniform1f(uUseOcclusion, useOcclusion ? 1f : 0f);
            GLES30.glUniform1f(uDispTexels, 0.012f * PARALLAX_AMOUNT * lowResW);
            GLES30.glUniform1f(uLowResWidth, lowResW);
            GLES30.glUniform1f(uFrameWidth, CAP_W);
            int half = surfaceW / 2;
            // keep the captured 16:9 aspect inside each eye's quad (letterbox, no stretch)
            float aspect = (float) CAP_W / (float) CAP_H;
            int cw = half, ch = surfaceH, ox = 0, oy = 0;
            if (half / (float) surfaceH > aspect) { cw = (int) (surfaceH * aspect); ox = (half - cw) / 2; }
            else { ch = (int) (half / aspect); oy = (surfaceH - ch) / 2; }
            GLES30.glViewport(ox, oy, cw, ch);
            GLES30.glUniform1f(uEye, -1f);
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
            GLES30.glViewport(half + ox, oy, cw, ch);
            GLES30.glUniform1f(uEye, 1f);
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
            if (frames >= 120 && !dumped) { dumped = true; dumpSbs(surfaceW, surfaceH); }
            statDrawNs += System.nanoTime() - tDraw0;
            statDraws++;
        }

        /** Rebuild the per-eye offset map from the current depth texture (Moonlight XR offsets pass). */
        private void renderOffsetMap() {
            try {
                if (lowResW == 0) {
                    // one offset texel per depth texel (we already have the model's 512x288 depth)
                    lowResW = DEPTH_W; lowResH = DEPTH_H;
                    int[] t = new int[1];
                    GLES30.glGenTextures(1, t, 0); offsetTex = t[0];
                    GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, offsetTex);
                    GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
                            lowResW, lowResH, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE);
                    GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE);
                    GLES30.glGenFramebuffers(1, t, 0); offsetFbo = t[0];
                    GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, offsetFbo);
                    GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                            GLES30.GL_TEXTURE_2D, offsetTex, 0);
                    int ost = GLES30.glCheckFramebufferStatus(GLES30.GL_FRAMEBUFFER);
                    GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
                    offsetOk = (ost == GLES30.GL_FRAMEBUFFER_COMPLETE);
                    Log.i(TAG, "offset map allocated " + lowResW + "x" + lowResH + " fbo=" + ost);
                    if (!offsetOk) return;
                }
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, offsetFbo);
                GLES30.glViewport(0, 0, lowResW, lowResH);
                GLES30.glDisable(GLES30.GL_BLEND);
                GLES30.glUseProgram(offsetProgram);
                GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, depthTex);
                GLES30.glUniform1i(uOffDepth, 0);
                // dispTexels = separation_signed_px; conv = 0.5 (our convergence is fixed at 0.5)
                GLES30.glUniform1f(uOffDisp, 0.012f * PARALLAX_AMOUNT * lowResW);
                GLES30.glUniform1f(uOffConv, 0.5f);
                GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
                GLES30.glViewport(0, 0, surfaceW, surfaceH);
            } catch (Throwable t) { Log.e(TAG, "offset map", t); offsetOk = false; }
        }

        private boolean dumped = false;
        boolean isOcclusionOn() { return offsetOk && lowResW > 0; }

        void releaseMotion() {
            if (motion != null) { try { motion.release(); } catch (Throwable ignored) {} motion = null; motionOk = false; }
        }

        private void dumpSbs(int w, int h) {
            try {
                ByteBuffer bb = ByteBuffer.allocateDirect(w * h * 4);
                GLES30.glReadPixels(0, 0, w, h, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, bb);
                Bitmap b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
                b.copyPixelsFromBuffer(bb);
                java.io.File f = new java.io.File(getExternalFilesDir(null), "sbs_dump.png");
                java.io.FileOutputStream fo = new java.io.FileOutputStream(f);
                b.compress(Bitmap.CompressFormat.PNG, 100, fo);
                fo.close();
                Log.i(TAG, "dumped " + f);
                // also publish a MediaStore copy for adb pull
                android.content.ContentValues v = new android.content.ContentValues();
                v.put(android.provider.MediaStore.Images.Media.DISPLAY_NAME, "sbs_dump.png");
                v.put(android.provider.MediaStore.Images.Media.MIME_TYPE, "image/png");
                v.put(android.provider.MediaStore.Images.Media.RELATIVE_PATH, "Pictures/StereoWindow");
                android.net.Uri uri = getContentResolver().insert(
                        android.provider.MediaStore.Images.Media.EXTERNAL_CONTENT_URI, v);
                java.io.OutputStream os = getContentResolver().openOutputStream(uri);
                b.compress(Bitmap.CompressFormat.PNG, 100, os);
                os.close();
                Log.i(TAG, "dumped media " + uri);
            } catch (Throwable t) { Log.e(TAG, "dump", t); }
        }
    }

    @Override protected void onDestroy() {
        try { if (renderer != null) renderer.releaseMotion(); } catch (Throwable ignored) {}
        try { if (vd != null) vd.release(); } catch (Throwable ignored) {}
        try { if (projection != null) projection.stop(); } catch (Throwable ignored) {}
        try { if (reader != null) reader.close(); } catch (Throwable ignored) {}
        try { if (depthInterp != null) depthInterp.close(); } catch (Throwable ignored) {}
        try { if (gpuDelegate != null) gpuDelegate.close(); } catch (Throwable ignored) {}
        super.onDestroy();
    }
}
