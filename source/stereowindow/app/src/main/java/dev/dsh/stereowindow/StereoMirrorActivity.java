package dev.dsh.stereowindow;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.ColorStateList;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.graphics.drawable.RippleDrawable;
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
import android.util.TypedValue;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.View;
import android.view.animation.DecelerateInterpolator;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.TextView;
import android.widget.Toast;

import java.nio.ByteBuffer;
import java.util.Locale;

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

    // depth model: edgepad_512x288_fp16.tflite (moonlight XR 0.5 EdgePad) on the LiteRT GPU delegate
    // route): in [1,288,512,3] float32 0..1, out [1,288,512] float32. CPU fallback: 256 int8.
    private static int DEPTH_W = 512, DEPTH_H = 288;
    private static final int DEPTH_RATE_GPU = 20;   // maps/s (moonlight DEPTH_RATE_DEFAULT)
    private static final int DEPTH_RATE_CPU = 8;
    private boolean depthOnGpu = false;
    private org.tensorflow.lite.gpu.GpuDelegate gpuDelegate;
    // ---- startup depth warmup (compiled kernels / delegate reused on capture start) ----
    private volatile org.tensorflow.lite.Interpreter warmInterp;
    private volatile org.tensorflow.lite.gpu.GpuDelegate warmDelegate;
    private volatile boolean warmOnGpu = false;
    private volatile int warmW = 0, warmH = 0;
    // Depth engines: LiteRT/TFLite (Moonlight 512x288 GPU, 256 int8 CPU) or MNN (Thru3D 320x192 fp16 CPU).
    private static final int ENGINE_TFLITE = 0, ENGINE_MNN = 1;
    private volatile int depthEngine = ENGINE_TFLITE;
    private volatile long mnnHandle = 0;      // MnnDepth native handle for the CPU fallback
    private volatile int warmEngine = ENGINE_TFLITE;
    private volatile long warmMnnHandle = 0;
    private static final int DEPTH_W_CPU = 320, DEPTH_H_CPU = 192; // ZipDepth base 320x192 fp16 (MNN CPU)
    private volatile long depthPeriodNs = 1_000_000_000L / DEPTH_RATE_GPU;
    // Moonlight XR tuned constants (see moonlight_xr_tuning_notes.md)
    // Separation ("3D depth strength") in permille of frame width; Moonlight defaults:
    // Comfort 0.3%, Balanced 0.6% (default), Strong 0.9%, range up to 1.5% in 0.1% steps.
    // Shader k = eye * 0.012 * amount => full disparity = 1.2% * amount, amount = permille / 12.
    private static final String PREFS = "anyto3d";
    private static final String PREF_SEP_TENTHS = "separation_tenths";
    private static final String PREF_SW_MOTION = "sw_motion";     // frame interpolation on/off
    private static final String PREF_SW_OCCLUSION = "sw_occlusion"; // occlusion gather on/off
    private static final String PREF_SW_RATE = "sw_rate";         // 1=20/s, 0=8/s
    private static final String PREF_SW_MODEL = "sw_model";       // 1=512 GPU, 0=320 MNN CPU
    private static final String PREF_SW_FPS = "sw_fps";           // debug FPS overlay on/off
    private static final String PREF_SW_DEPTHVIEW = "sw_depth_view"; // grayscale depth map view on/off
    private static final String PREF_PRESET = "preset_";          // +0..4: saved settings snapshots (sub menu)
    private static final String PREF_WEB_SHARE = "web_share";     // (legacy) LAN web share was a 3D switch
    private static final int WEB_PORT = 8081;
    private static final int REQ_SHARE = 2002;                    // MediaProjection chooser for 画面共享
    private static final String PREF_SHARE_PERF = "share_perf";   // 画面共享画质：false=原生, true=性能
    private static final String PREF_SR_ON = "sr_on_";            // +0=CAS,1=SGSR1,2=Anime4K,3=FSR1 EASU
    private static final String PREF_SR_PCT = "sr_pct_";          // +index, 0..100
    private static final String[] SR_NAMES = {"CAS 锐化", "SGSR1 超分", "Anime4K 超分", "FSR1 EASU"};
    private static final int SEP_MIN_TENTHS = 3;     // 0.3%
    private static final int SEP_MAX_TENTHS = 15;    // 1.5%
    private static final int SEP_DEFAULT_TENTHS = 6; // 0.6% (Moonlight "Balanced")
    private static volatile float parallaxAmount = 0.5f; // updated live by the settings slider
    private static final int DEPTH_TAU_MS = 30;      // per-texel temporal smoothing of the raw model output
    private static final int RANGE_TAU_MS = 150;     // smoothing of the depth normalisation range
    private static final float EDGE_FADE_PX = 8f;    // shift fades out over this many pixels at each side
    private static final float SRC_INSET_PX = 0.5f;  // keep the shifted sample half a pixel inside the frame
    private static final boolean DEPTH_ENABLED = true;
    // factory default super-resolution options (also used by the reset button)
    private static final boolean[] SR_DEFAULT_ON = {true, false, true, true};
    private static final int[] SR_DEFAULT_PCT = {100, 50, 125, 42};

    private GLSurfaceView view;
    private Renderer renderer;
    private MediaProjection projection;
    private VirtualDisplay vd;
    private ImageReader reader;
    // ---- home menu / settings / capture state ----
    private View menuView, settingsView;
    private View shareView;
    private boolean shareVisible = false;
    private volatile boolean shareCapture = false;  // true: sharing raw captured window frames (not 3D)
    // ---- 画面共享画质模式：原生（原分辨率/30fps）vs 性能（800px/12fps，省 CPU 与带宽） ----
    private volatile boolean sharePerfMode = false;
    private Button shareNativeBtn, sharePerfBtn;
    private TextView shareQualityDesc;
    private long lastSharePerfAcceptMs = 0;
    private TextView sepValueText;
    private BigThumbSeekBar sepSeek;
    // ---- independent performance switches (A/B testing) ----
    private volatile boolean swMotion = true;
    private volatile boolean swOcclusion = true;
    private volatile boolean swRateHigh = true;  // 20/s vs 8/s
    private volatile boolean swModelGpu = true;  // 512 fp16 GPU vs 256 int8 CPU
    private volatile boolean swDebugFps = true;  // show temporary debug FPS overlay
    private volatile boolean depthSwitching = false;
    private final Button[] swBtnsSettings = new Button[6];
    private final Button[] swBtnsPlay = new Button[6];
    // ---- super-resolution / sharpening options: switch + strength slider ----
    private final boolean[] srOn = SR_DEFAULT_ON.clone();
    private final int[] srPct = SR_DEFAULT_PCT.clone();
    private final float[] srStrength = new float[4]; // 0..1 (Anime4K 0..2, EASU 0..1)
    private boolean srSync = false;
    private final Button[] srSwitchSettings = new Button[4], srSwitchPlay = new Button[4];
    private final BigThumbSeekBar[] srSeekSettings = new BigThumbSeekBar[4], srSeekPlay = new BigThumbSeekBar[4];
    private final TextView[] srValSettings = new TextView[4], srValPlay = new TextView[4];
    // ---- grayscale depth view: show the normalised depth map instead of the final stereo image ----
    private volatile boolean swDepthView = false;   // pref sw_depth_view (default off = final composite)
    private TextView playSepValue;                  // current value shown beside "3D 深度强度" in sub menu
    // ---- 5 settings presets ("+" slots at the top of the sub menu) ----
    private static final int PRESET_SLOTS = 5;
    private final Button[] presetBtns = new Button[PRESET_SLOTS];
    private final String[] presetData = new String[PRESET_SLOTS]; // null = empty slot ("+")
    private View presetPopup;                       // apply / overwrite / delete popup for a saved slot
    // ---- LAN web sharing: MJPEG server for the left-eye view (browser on any device in the LAN) ----
    private volatile boolean webShare = false;
    private volatile LanWebServer webServer;
    private TextView webUrlView;
    // ---- temporary debug FPS overlay ----
    private TextView debugFpsView;
    private int separationTenths = SEP_DEFAULT_TENTHS;
    private boolean sepSync = false;
    // ---- in-playback overlay: gear button (top-left) + secondary depth menu ----
    private FrameLayout playOverlay;
    private GearView gearView;
    private View subMenu;
    private BigThumbSeekBar playSepSeek;
    private float lastPointerX = Float.NaN, lastPointerY = Float.NaN;
    private long lastMenuToggleNs = 0;
    private boolean touchActive = false;
    // ---- "click the captured window" hint: shown until the capture stops being black ----
    private TextView captureHintView;
    private volatile boolean captureHintDismissed = false;
    private int nonBlackStreak = 0; // accessed only on the image callback thread
    private static final int NON_BLACK_CONFIRM = 3;
    private static boolean isBlackBitmap(Bitmap b) {
        try {
            int w = b.getWidth(), h = b.getHeight();
            int stepX = Math.max(1, w / 40), stepY = Math.max(1, h / 24);
            int samples = 0, bright = 0;
            for (int y = 0; y < h; y += stepY) {
                for (int x = 0; x < w; x += stepX) {
                    int p = b.getPixel(x, y);
                    int r = (p >> 16) & 0xFF, g = (p >> 8) & 0xFF, bl = p & 0xFF;
                    int lum = (r * 299 + g * 587 + bl * 114) / 1000;
                    if (lum > 24) bright++;
                    samples++;
                }
            }
            return bright * 100f / Math.max(1, samples) < 1.5f;
        } catch (Throwable t) {
            return false; // on detection error treat as non-black so the hint never gets stuck
        }
    }
    // Hide gear 3 s after the pointer stops being detected inside our window.
    private volatile long lastPointerActiveNs = 0;
    private static final long GEAR_IDLE_NS = 3_000_000_000L;
    private final Runnable gearWatchdog = new Runnable() {
        @Override public void run() {
            if (captureActive) {
                if (!touchActive && lastPointerActiveNs > 0
                        && System.nanoTime() - lastPointerActiveNs >= GEAR_IDLE_NS) {
                    hideGearAndSubMenu();
                }
                uiHandler.postDelayed(this, 500);
            }
        }
    };
    private boolean settingsVisible = false;
    private boolean chooserOpen = false;
    private boolean capturePending = false;
    private volatile boolean captureActive = false;
    private volatile boolean captureSeenVisible = false;     // first frame / visible callback seen
    private volatile boolean captureContentVisible = false; // last onCapturedContentVisibilityChanged value
    private volatile float contentAspect = 0f;               // source app window w/h from onCapturedContentResize (0 = unknown)
    private final Handler uiHandler = new Handler(Looper.getMainLooper());
    private final Runnable hiddenReturn = new Runnable() {
        @Override public void run() {
            if (captureActive && captureSeenVisible && !captureContentVisible) {
                returnToMenu("captured app closed/hidden");
            }
        }
    };
    private final MediaProjection.Callback projectionCallback = new MediaProjection.Callback() {
        @Override public void onStop() {
            Log.i(TAG, "projection onStop");
            uiHandler.post(() -> { if (captureActive) returnToMenu("projection stopped"); });
        }
        @Override public void onCapturedContentVisibilityChanged(boolean isCapturedContentVisible) {
            Log.i(TAG, "captured content visible=" + isCapturedContentVisible);
            uiHandler.post(() -> {
                if (!captureActive) return;
                captureContentVisible = isCapturedContentVisible;
                if (isCapturedContentVisible) {
                    captureSeenVisible = true;
                    uiHandler.removeCallbacks(hiddenReturn);
                } else if (captureSeenVisible) {
                    // single-app capture: the chosen app went away (closed / sent to background)
                    uiHandler.removeCallbacks(hiddenReturn);
                    uiHandler.postDelayed(hiddenReturn, 400);
                }
            });
        }
        @Override public void onCapturedContentResize(int width, int height) {
            Log.i(TAG, "captured content resize " + width + "x" + height);
            if (width > 0 && height > 0) {
                contentAspect = (float) width / (float) height;
            }
        }
    };
    private volatile Bitmap pendingBitmap;
    // static-frame fast pass: compare a 160x90 downscale of consecutive capture frames
    private static final int PROBE_W = 160, PROBE_H = 90;
    private Bitmap frameProbe;
    private Canvas frameProbeCanvas;
    private Paint frameProbePaint;
    private final int[] frameProbePx = new int[PROBE_W * PROBE_H];
    private int[] frameProbePrev;
    private volatile boolean frameNearlyStatic = false;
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
    private int statFrames, statDraws, statMotionUsed;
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

        buildUi(root);
        loadSettings();
        startDepthWarmup();
        showMenuUi();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ && requestCode != REQ_SHARE) return;
        chooserOpen = false;
        final boolean shareMode = requestCode == REQ_SHARE;
        if (resultCode != RESULT_OK || data == null) {
            Log.w(TAG, shareMode ? "share chooser denied" : "capture denied");
            Toast.makeText(this, "未授权屏幕采集", Toast.LENGTH_SHORT).show();
            shareCapture = false;
            return;
        }
        final int code = resultCode;
        final Intent intentData = data;
        shareCapture = shareMode;
        captureActive = true;
        capturePending = true;
        captureSeenVisible = false;
        captureContentVisible = false;
        if (shareMode) {
            webShare = true;
            startWebShare();
            showShareStatusUi();
        } else {
            showCaptureUi();
        }
        startForegroundService(new Intent(this, CaptureFgService.class));
        uiHandler.postDelayed(() -> {
            if (!captureActive) return;
            try {
                beginProjection(code, intentData);
            } catch (Throwable t) {
                Log.e(TAG, "beginProjection failed", t);
                returnToMenu("projection start failed");
            }
        }, 1200);
    }

    // ===================== main menu / settings UI =====================

    private int dp(float v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private Button makeMenuButton(String text, boolean primary) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 24);
        b.setTextColor(primary ? 0xFFFFFFFF : 0xFFE6EDF7);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setGravity(Gravity.CENTER);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setPadding(dp(16), 0, dp(16), 0);
        b.setStateListAnimator(null);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(primary ? 0xFF2D7FF9 : 0xFF1A212C);
        bg.setCornerRadius(dp(18));
        bg.setStroke(dp(1), primary ? 0xFF2D7FF9 : 0xFF2C3848);
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x55FFFFFF), bg, null));
        return b;
    }

    private LinearLayout.LayoutParams menuButtonLp(int widthDp, int heightDp, int bottomDp) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(dp(widthDp), dp(heightDp));
        lp.gravity = Gravity.CENTER_HORIZONTAL;
        lp.bottomMargin = dp(bottomDp);
        return lp;
    }

    private View buildMenu() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER);
        box.setBackgroundColor(0xFF0D1117);
        box.setPadding(dp(24), dp(24), dp(24), dp(24));

        TextView title = new TextView(this);
        title.setText("anyto3d");
        title.setTextColor(0xFFFFFFFF);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 46);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setGravity(Gravity.CENTER);
        box.addView(title, new LinearLayout.LayoutParams(-2, -2));

        TextView sub = new TextView(this);
        sub.setText("任意 2D 窗口 · 实时 3D 立体化");
        sub.setTextColor(0xFF8B95A5);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        sub.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams subLp = new LinearLayout.LayoutParams(-2, -2);
        subLp.topMargin = dp(8);
        subLp.bottomMargin = dp(40);
        box.addView(sub, subLp);

        Button start = makeMenuButton("开始", true);
        start.setOnClickListener(v -> onStartClicked());
        box.addView(start, menuButtonLp(360, 76, 18));

        Button settings = makeMenuButton("设置", false);
        settings.setOnClickListener(v -> openSettings());
        box.addView(settings, menuButtonLp(360, 68, 14));

        // separate top-level entry: LAN raw-screen sharing (independent from the 3D feature)
        Button share = makeMenuButton("画面共享", false);
        share.setOnClickListener(v -> onShareClicked());
        box.addView(share, menuButtonLp(360, 68, 12));

        Button exit = makeMenuButton("退出", false);
        exit.setOnClickListener(v -> onExitClicked());
        box.addView(exit, menuButtonLp(360, 68, 0));

        return box;
    }

    /** Status page shown while the selected window's raw picture is shared over the LAN. */
    private View buildSharePage() {
        FrameLayout page = new FrameLayout(this);
        page.setBackgroundColor(0xFF0D1117);

        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(36), dp(30), dp(36), dp(30));
        GradientDrawable cbg = new GradientDrawable();
        cbg.setColor(0xFF141B25);
        cbg.setCornerRadius(dp(24));
        cbg.setStroke(dp(1), 0xFF2A3544);
        card.setBackground(cbg);

        TextView title = new TextView(this);
        title.setText("画面共享中");
        title.setTextColor(0xFFFFFFFF);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 30);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(title, new LinearLayout.LayoutParams(-2, -2));

        TextView desc = new TextView(this);
        desc.setText("正在把所选窗口的原始画面实时共享到局域网，网页里看到的就是该窗口的画面流。可在下方切换画质模式。");
        desc.setTextColor(0xFF8B95A5);
        desc.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        desc.setLineSpacing(dp(4), 1f);
        LinearLayout.LayoutParams descLp = new LinearLayout.LayoutParams(-1, -2);
        descLp.topMargin = dp(10);
        card.addView(desc, descLp);

        // quality mode: 原生 (native resolution / full 30fps) vs 性能 (800px / ~12fps)
        LinearLayout qualityRow = new LinearLayout(this);
        qualityRow.setOrientation(LinearLayout.HORIZONTAL);
        shareNativeBtn = makeSwitchButton("原生", false);
        shareNativeBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        shareNativeBtn.setOnClickListener(v -> setShareQuality(false));
        LinearLayout.LayoutParams q1 = new LinearLayout.LayoutParams(0, dp(58), 1f);
        qualityRow.addView(shareNativeBtn, q1);
        sharePerfBtn = makeSwitchButton("性能", false);
        sharePerfBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        sharePerfBtn.setOnClickListener(v -> setShareQuality(true));
        LinearLayout.LayoutParams q2 = new LinearLayout.LayoutParams(0, dp(58), 1f);
        q2.leftMargin = dp(10);
        qualityRow.addView(sharePerfBtn, q2);
        LinearLayout.LayoutParams qualityLp = new LinearLayout.LayoutParams(-1, -2);
        qualityLp.topMargin = dp(18);
        card.addView(qualityRow, qualityLp);

        shareQualityDesc = new TextView(this);
        shareQualityDesc.setTextColor(0xFF8B95A5);
        shareQualityDesc.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        LinearLayout.LayoutParams qdescLp = new LinearLayout.LayoutParams(-1, -2);
        qdescLp.topMargin = dp(8);
        card.addView(shareQualityDesc, qdescLp);
        refreshShareQualityUi();

        webUrlView = new TextView(this);
        webUrlView.setTextColor(0xFF4C9AFF);
        webUrlView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 24);
        webUrlView.setTypeface(Typeface.DEFAULT_BOLD);
        webUrlView.setLineSpacing(dp(4), 1f);
        webUrlView.setVisibility(View.GONE);
        LinearLayout.LayoutParams webLp = new LinearLayout.LayoutParams(-1, -2);
        webLp.topMargin = dp(20);
        card.addView(webUrlView, webLp);

        TextView hint = new TextView(this);
        hint.setText("· 同一 Wi-Fi 下的电脑 / 手机 / 平板浏览器打开上面的网址即可观看。\n· 也支持 /stream（MJPEG 流）和 /snapshot.jpg（单帧）。\n· 点击「停止共享」或退出应用后服务停止；被共享的窗口关闭或隐藏时也会自动停止。");
        hint.setTextColor(0xFF8B95A5);
        hint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        hint.setLineSpacing(dp(4), 1f);
        LinearLayout.LayoutParams hintLp = new LinearLayout.LayoutParams(-1, -2);
        hintLp.topMargin = dp(16);
        card.addView(hint, hintLp);

        Button stop = makeMenuButton("停止共享", true);
        stop.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        stop.setOnClickListener(v -> returnToMenu("share stop"));
        LinearLayout.LayoutParams stopLp = new LinearLayout.LayoutParams(-1, dp(62));
        stopLp.topMargin = dp(24);
        card.addView(stop, stopLp);

        FrameLayout inner = new FrameLayout(this);
        FrameLayout.LayoutParams cardLp = new FrameLayout.LayoutParams(dp(560), -2);
        cardLp.gravity = Gravity.CENTER;
        inner.addView(card, cardLp);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setVerticalScrollBarEnabled(false);
        scroll.addView(inner, new ScrollView.LayoutParams(-1, -2));
        page.addView(scroll, new FrameLayout.LayoutParams(-1, -1));
        return page;
    }

    private View buildSettings() {
        FrameLayout page = new FrameLayout(this);
        page.setBackgroundColor(0xFF0D1117);

        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(36), dp(30), dp(36), dp(30));
        GradientDrawable cbg = new GradientDrawable();
        cbg.setColor(0xFF141B25);
        cbg.setCornerRadius(dp(24));
        cbg.setStroke(dp(1), 0xFF2A3544);
        card.setBackground(cbg);

        TextView title = new TextView(this);
        title.setText("设置");
        title.setTextColor(0xFFFFFFFF);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 30);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(title, new LinearLayout.LayoutParams(-2, -2));

        TextView label = new TextView(this);
        label.setText("3D 深度强度");
        label.setTextColor(0xFFE6EDF7);
        label.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        LinearLayout.LayoutParams labelLp = new LinearLayout.LayoutParams(-2, -2);
        labelLp.topMargin = dp(26);
        card.addView(label, labelLp);

        sepValueText = new TextView(this);
        sepValueText.setTextColor(0xFF4C9AFF);
        sepValueText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28);
        sepValueText.setTypeface(Typeface.DEFAULT_BOLD);
        LinearLayout.LayoutParams valueLp = new LinearLayout.LayoutParams(-2, -2);
        valueLp.topMargin = dp(6);
        card.addView(sepValueText, valueLp);

        sepSeek = new BigThumbSeekBar(this);
        sepSeek.setMax(SEP_MAX_TENTHS - SEP_MIN_TENTHS);
        sepSeek.setProgressTintList(ColorStateList.valueOf(0xFF4C9AFF));
        sepSeek.setProgressBackgroundTintList(ColorStateList.valueOf(0xFF2B3646));
        LinearLayout.LayoutParams seekLp = new LinearLayout.LayoutParams(-1, dp(60));
        seekLp.topMargin = dp(8);
        card.addView(sepSeek, seekLp);
        sepSeek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                if (sepSync) return;
                int tenths = SEP_MIN_TENTHS + progress;
                applySeparationTenths(tenths);
                if (fromUser) saveSeparationTenths(tenths);
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) { sepSeek.setThumbActive(true); }
            @Override public void onStopTrackingTouch(SeekBar seekBar) { sepSeek.setThumbActive(false); }
        });

        buildSwitchControls(card, false);

        TextView hint = new TextView(this);
        hint.setText("参考 Moonlight XR 的 separation 参数：\n舒适 0.3%  ·  均衡 0.6%（默认）  ·  强 0.9%  ·  上限 1.5%\n数值越大立体感越强，过大可能更容易眩晕。");
        hint.setTextColor(0xFF8B95A5);
        hint.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14);
        hint.setLineSpacing(dp(4), 1f);
        LinearLayout.LayoutParams hintLp = new LinearLayout.LayoutParams(-2, -2);
        hintLp.topMargin = dp(12);
        card.addView(hint, hintLp);

        Button reset = makeMenuButton("初始化设置", false);
        reset.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        reset.setOnClickListener(v -> confirmResetSettings());
        LinearLayout.LayoutParams resetLp = new LinearLayout.LayoutParams(-1, dp(60));
        resetLp.topMargin = dp(26);
        card.addView(reset, resetLp);

        Button back = makeMenuButton("返回", false);
        back.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        back.setOnClickListener(v -> closeSettings());
        LinearLayout.LayoutParams backLp = new LinearLayout.LayoutParams(-1, dp(60));
        backLp.topMargin = dp(12);
        card.addView(back, backLp);

        FrameLayout inner = new FrameLayout(this);
        FrameLayout.LayoutParams cardLp = new FrameLayout.LayoutParams(dp(520), -2);
        cardLp.gravity = Gravity.CENTER;
        inner.addView(card, cardLp);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setVerticalScrollBarEnabled(false);
        scroll.addView(inner, new ScrollView.LayoutParams(-1, -2));
        page.addView(scroll, new FrameLayout.LayoutParams(-1, -1));
        return page;
    }

    private View buildPlayOverlay() {
        playOverlay = new FrameLayout(this);
        playOverlay.setVisibility(View.GONE);
        playOverlay.setClickable(false);

        gearView = new GearView(this);
        gearView.setOnClickListener(v -> toggleSubMenu());
        FrameLayout.LayoutParams gearLp = new FrameLayout.LayoutParams(dp(88), dp(88));
        gearLp.gravity = Gravity.TOP | Gravity.START;
        gearLp.leftMargin = dp(16);
        gearLp.topMargin = dp(14);
        playOverlay.addView(gearView, gearLp);

        debugFpsView = new TextView(this);
        debugFpsView.setTextColor(0xFF7CFFB2);
        debugFpsView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15);
        debugFpsView.setTypeface(Typeface.MONOSPACE);
        debugFpsView.setBackgroundColor(0xAA000000);
        debugFpsView.setPadding(dp(10), dp(8), dp(10), dp(8));
        debugFpsView.setClickable(false);
        debugFpsView.setVisibility(View.GONE);
        FrameLayout.LayoutParams dbgLp = new FrameLayout.LayoutParams(-2, -2);
        dbgLp.gravity = Gravity.TOP | Gravity.END;
        dbgLp.rightMargin = dp(16);
        dbgLp.topMargin = dp(14);
        playOverlay.addView(debugFpsView, dbgLp);

        LinearLayout menuContent = new LinearLayout(this);
        menuContent.setOrientation(LinearLayout.VERTICAL);
        menuContent.setPadding(dp(24), dp(18), dp(24), dp(20));

        // ---- 5 preset slots at the top: empty shows "+" (tap = save current settings) ----
        LinearLayout presetRow = new LinearLayout(this);
        presetRow.setOrientation(LinearLayout.HORIZONTAL);
        for (int i = 0; i < PRESET_SLOTS; i++) {
            final int idx = i;
            Button pb = makeSwitchButton("+", true);
            pb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 26);
            pb.setPadding(0, 0, 0, 0);
            pb.setOnClickListener(v -> onPresetSlotClick(idx));
            LinearLayout.LayoutParams plp = new LinearLayout.LayoutParams(0, dp(54), 1f);
            if (i > 0) plp.leftMargin = dp(8);
            presetRow.addView(pb, plp);
            presetBtns[i] = pb;
        }
        LinearLayout.LayoutParams presetRowLp = new LinearLayout.LayoutParams(dp(430), -2);
        presetRowLp.bottomMargin = dp(10);
        menuContent.addView(presetRow, presetRowLp);
        refreshPresetUi();

        // Label + live value + slider + end marks grouped in one tinted card so it is obvious the
        // slider controls "3D 深度强度".
        LinearLayout sepCard = new LinearLayout(this);
        sepCard.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable sepBg = new GradientDrawable();
        sepBg.setColor(0x140B57D0);
        sepBg.setCornerRadius(dp(14));
        sepBg.setStroke(dp(1), 0x330B57D0);
        sepCard.setBackground(sepBg);
        sepCard.setPadding(dp(16), dp(10), dp(16), dp(8));

        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        TextView title = new TextView(this);
        title.setText("3D 深度强度");
        title.setTextColor(0xFF151A21);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        header.addView(title, new LinearLayout.LayoutParams(0, -2, 1f));
        playSepValue = new TextView(this);
        playSepValue.setTextColor(0xFF0B57D0);
        playSepValue.setTextSize(TypedValue.COMPLEX_UNIT_SP, 22);
        playSepValue.setTypeface(Typeface.DEFAULT_BOLD);
        playSepValue.setGravity(Gravity.END);
        header.addView(playSepValue, new LinearLayout.LayoutParams(-2, -2));
        sepCard.addView(header, new LinearLayout.LayoutParams(-1, -2));

        playSepSeek = new BigThumbSeekBar(this);
        playSepSeek.setMax(SEP_MAX_TENTHS - SEP_MIN_TENTHS);
        playSepSeek.setProgressTintList(ColorStateList.valueOf(0xFF0B57D0));
        playSepSeek.setProgressBackgroundTintList(ColorStateList.valueOf(0x40000000));
        LinearLayout.LayoutParams sLp = new LinearLayout.LayoutParams(-1, dp(64));
        sLp.topMargin = dp(2);
        sepCard.addView(playSepSeek, sLp);
        playSepSeek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                if (sepSync) return;
                int tenths = SEP_MIN_TENTHS + progress;
                applySeparationTenths(tenths);
                saveSeparationTenths(tenths);
            }
            @Override public void onStartTrackingTouch(SeekBar seekBar) { playSepSeek.setThumbActive(true); }
            @Override public void onStopTrackingTouch(SeekBar seekBar) { playSepSeek.setThumbActive(false); }
        });

        LinearLayout sepScale = new LinearLayout(this);
        sepScale.setOrientation(LinearLayout.HORIZONTAL);
        TextView sepMinLbl = new TextView(this);
        sepMinLbl.setText("0.3% 舒适");
        sepMinLbl.setTextColor(0xFF5B6675);
        sepMinLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        sepScale.addView(sepMinLbl, new LinearLayout.LayoutParams(0, -2, 1f));
        TextView sepMaxLbl = new TextView(this);
        sepMaxLbl.setText("1.5% 上限");
        sepMaxLbl.setTextColor(0xFF5B6675);
        sepMaxLbl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        sepMaxLbl.setGravity(Gravity.END);
        sepScale.addView(sepMaxLbl, new LinearLayout.LayoutParams(0, -2, 1f));
        sepCard.addView(sepScale, new LinearLayout.LayoutParams(-1, -2));

        LinearLayout.LayoutParams sepCardLp = new LinearLayout.LayoutParams(dp(430), -2);
        sepCardLp.topMargin = dp(2);
        menuContent.addView(sepCard, sepCardLp);

        Button subHome = makeSwitchButton("回到主界面", true);
        styleSwitchButton(subHome, true, true);
        subHome.setOnClickListener(v -> returnToMenu("submenu home"));
        LinearLayout.LayoutParams homeLp = new LinearLayout.LayoutParams(-1, dp(54));
        homeLp.topMargin = dp(12);
        menuContent.addView(subHome, homeLp);

        buildSwitchControls(menuContent, true);

        captureHintView = new TextView(this);
        captureHintView.setText("请点击被克隆窗口激活画面");
        captureHintView.setTextColor(0xFFFFFFFF);
        captureHintView.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28);
        captureHintView.setTypeface(Typeface.DEFAULT_BOLD);
        captureHintView.setGravity(Gravity.CENTER);
        captureHintView.setClickable(false);
        captureHintView.setVisibility(View.GONE);
        FrameLayout.LayoutParams hintLp = new FrameLayout.LayoutParams(-2, -2);
        hintLp.gravity = Gravity.CENTER;
        playOverlay.addView(captureHintView, hintLp);

        MaxHeightScrollView subScroll = new MaxHeightScrollView(this, dp(560));
        GradientDrawable sbg = new GradientDrawable();
        // 白色底，透明度 70%（alpha 70% ≈ 0xB3；30% 透明）
        sbg.setColor(0xB3FFFFFF);
        sbg.setCornerRadius(dp(20));
        sbg.setStroke(dp(1), 0x66FFFFFF);
        subScroll.setBackground(sbg);
        subScroll.setElevation(dp(12));
        subScroll.setClickable(true);
        subScroll.addView(menuContent, new FrameLayout.LayoutParams(-1, -2));
        subMenu = subScroll;

        subMenu.setVisibility(View.GONE);
        FrameLayout.LayoutParams subLp = new FrameLayout.LayoutParams(-2, -2);
        subLp.gravity = Gravity.TOP | Gravity.START;
        subLp.leftMargin = dp(16);
        subLp.topMargin = dp(14 + 88 + 10);
        playOverlay.addView(subMenu, subLp);
        return playOverlay;
    }

    private void buildUi(FrameLayout root) {
        menuView = buildMenu();
        root.addView(menuView, new FrameLayout.LayoutParams(-1, -1));
        settingsView = buildSettings();
        settingsView.setVisibility(View.GONE);
        root.addView(settingsView, new FrameLayout.LayoutParams(-1, -1));
        shareView = buildSharePage();
        shareView.setVisibility(View.GONE);
        root.addView(shareView, new FrameLayout.LayoutParams(-1, -1));
        root.addView(buildPlayOverlay(), new FrameLayout.LayoutParams(-1, -1));
    }

    private void loadSettings() {
        SharedPreferences sp = getSharedPreferences(PREFS, MODE_PRIVATE);
        applySeparationTenths(sp.getInt(PREF_SEP_TENTHS, SEP_DEFAULT_TENTHS));
        swMotion = sp.getBoolean(PREF_SW_MOTION, true);
        swOcclusion = sp.getBoolean(PREF_SW_OCCLUSION, true);
        swRateHigh = sp.getBoolean(PREF_SW_RATE, true);
        swModelGpu = sp.getBoolean(PREF_SW_MODEL, true);
        swDebugFps = sp.getBoolean(PREF_SW_FPS, true);
        swDepthView = sp.getBoolean(PREF_SW_DEPTHVIEW, false);
        webShare = false; // only on while a share capture is running
        sharePerfMode = sp.getBoolean(PREF_SHARE_PERF, false);
        refreshShareQualityUi();
        for (int i = 0; i < PRESET_SLOTS; i++) presetData[i] = sp.getString(PREF_PRESET + i, null);
        for (int i = 0; i < 4; i++) {
            srOn[i] = sp.getBoolean(PREF_SR_ON + i, SR_DEFAULT_ON[i]);
            srPct[i] = Math.max(0, Math.min(srMax(i), sp.getInt(PREF_SR_PCT + i, SR_DEFAULT_PCT[i])));
            srStrength[i] = srOn[i] ? srPct[i] / 100f : 0f;
        }
        updateDepthRate();
        refreshSwitchUi();
        refreshSrUi();
        refreshPresetUi();
    }

    private void saveSwitches() {
        SharedPreferences.Editor ed = getSharedPreferences(PREFS, MODE_PRIVATE).edit();
        ed.putBoolean(PREF_SW_MOTION, swMotion)
          .putBoolean(PREF_SW_OCCLUSION, swOcclusion)
          .putBoolean(PREF_SW_RATE, swRateHigh)
          .putBoolean(PREF_SW_MODEL, swModelGpu)
          .putBoolean(PREF_SW_FPS, swDebugFps)
          .putBoolean(PREF_SW_DEPTHVIEW, swDepthView);
        for (int i = 0; i < 4; i++) {
            ed.putBoolean(PREF_SR_ON + i, srOn[i]).putInt(PREF_SR_PCT + i, srPct[i]);
        }
        ed.apply();
    }

    private void updateDepthRate() {
        depthPeriodNs = 1_000_000_000L / (swRateHigh ? 20 : 8);
    }

    /** Max slider percent per option: Anime4K line-boost can go up to 200%, others 100%. */
    private static int srMax(int i) { return i == 2 ? 200 : 100; }

    /** Apply one super-resolution option: switch state + strength percent. */
    private void applySr(int i, int pct, boolean on) {
        srPct[i] = Math.max(0, Math.min(srMax(i), pct));
        srOn[i] = on;
        srStrength[i] = on ? srPct[i] / 100f : 0f;
    }

    /** Ask for a second confirmation before restoring all settings to factory defaults. */
    private void confirmResetSettings() {
        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("初始化设置")
                .setMessage("确定将全部设置恢复为初始值？\n\n深度强度 0.6% · 插帧/遮挡/20ps/512GPU/帧数显示 开\nCAS 100% · SGSR1 关 · Anime4K 125% · FSR1 EASU 42%")
                .setNegativeButton("取消", null)
                .setPositiveButton("确定", (d, w) -> resetAllSettings())
                .show();
    }

    /** Restore every switch, depth strength and super-resolution option to its initial value. */
    private void resetAllSettings() {
        swMotion = true;
        swOcclusion = true;
        swRateHigh = true;
        updateDepthRate();
        boolean modelChanged = !swModelGpu;
        swModelGpu = true;
        if (modelChanged) switchDepthModel(true);
        swDebugFps = true;
        swDepthView = false;
        if (debugFpsView != null) debugFpsView.setVisibility(View.VISIBLE);
        for (int i = 0; i < 4; i++) applySr(i, SR_DEFAULT_PCT[i], SR_DEFAULT_ON[i]);
        applySeparationTenths(SEP_DEFAULT_TENTHS);
        saveSeparationTenths(SEP_DEFAULT_TENTHS);
        saveSwitches();
        refreshSwitchUi();
        refreshSrUi();
        Log.i(TAG, "settings reset to defaults");
    }

    private void saveSeparationTenths(int tenths) {
        getSharedPreferences(PREFS, MODE_PRIVATE).edit()
                .putInt(PREF_SEP_TENTHS, tenths).apply();
    }

    private static final String[] SW_LABELS = {"插帧", "遮挡", "深度率", "深度模型", "帧数显示", "灰度深度图"};

    private String swValue(int i) {
        switch (i) {
            case 0: return SW_LABELS[i] + "：" + (swMotion ? "开" : "关");
            case 1: return SW_LABELS[i] + "：" + (swOcclusion ? "开" : "关");
            case 2: return SW_LABELS[i] + "：" + (swRateHigh ? "20/s" : "8/s");
            case 3: return SW_LABELS[i] + "：" + (swModelGpu ? "EdgePad GPU" : "320 MNN");
            case 4: return SW_LABELS[i] + "：" + (swDebugFps ? "开" : "关");
            default: return SW_LABELS[i] + "：" + (swDepthView ? "开" : "关");
        }
    }

    private boolean swOn(int i) {
        switch (i) {
            case 0: return swMotion;
            case 1: return swOcclusion;
            case 2: return swRateHigh;
            case 3: return swModelGpu;
            case 4: return swDebugFps;
            default: return swDepthView;
        }
    }

    private Button makeSwitchButton(String text, boolean light) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setGravity(Gravity.CENTER);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setPadding(dp(8), 0, dp(8), 0);
        b.setStateListAnimator(null);
        return b;
    }

    private void styleSwitchButton(Button b, boolean on, boolean light) {
        if (b == null) return;
        int onBg = light ? 0xFF0B57D0 : 0xFF2D7FF9;
        int offBg = light ? 0xFFE8EEF6 : 0xFF1A212C;
        int stroke = light ? 0xFFB9C6D6 : 0xFF2C3848;
        GradientDrawable g = new GradientDrawable();
        g.setColor(on ? onBg : offBg);
        g.setCornerRadius(dp(14));
        g.setStroke(dp(1), on ? onBg : stroke);
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x55FFFFFF), g, null));
        b.setTextColor(on || !light ? 0xFFFFFFFF : 0xFF151A21);
    }

    /** Build 4 performance switches + 3 super-resolution (switch + slider) groups. */
    private void buildSwitchControls(LinearLayout container, boolean light) {
        Button[] btns = light ? swBtnsPlay : swBtnsSettings;
        for (int i = 0; i < SW_LABELS.length; i++) {
            Button b = makeSwitchButton("", light);
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(-1, dp(light ? 56 : 60));
            lp.topMargin = dp(i == 0 ? (light ? 12 : 24) : 8);
            container.addView(b, lp);
            btns[i] = b;
            final int idx = i;
            b.setOnClickListener(v -> toggleSwitch(idx));
        }

        Button[] srBtns = light ? srSwitchPlay : srSwitchSettings;
        BigThumbSeekBar[] srSeeks = light ? srSeekPlay : srSeekSettings;
        TextView[] srVals = light ? srValPlay : srValSettings;
        for (int i = 0; i < 4; i++) {
            Button sb = makeSwitchButton("", light);
            LinearLayout.LayoutParams sblp = new LinearLayout.LayoutParams(-1, dp(light ? 52 : 56));
            sblp.topMargin = dp(light ? 14 : 22);
            container.addView(sb, sblp);
            srBtns[i] = sb;
            final int idx = i;
            sb.setOnClickListener(v -> {
                applySr(idx, srPct[idx], !srOn[idx]);
                saveSwitches();
                refreshSrUi();
            });

            TextView val = new TextView(this);
            val.setTextSize(TypedValue.COMPLEX_UNIT_SP, light ? 14 : 15);
            val.setTypeface(Typeface.DEFAULT_BOLD);
            val.setTextColor(light ? 0xFF151A21 : 0xFF8B95A5);
            val.setGravity(Gravity.END);
            LinearLayout.LayoutParams vlp = new LinearLayout.LayoutParams(-1, -2);
            vlp.topMargin = dp(2);
            container.addView(val, vlp);
            srVals[i] = val;

            BigThumbSeekBar seek = new BigThumbSeekBar(this);
            seek.setMax(srMax(idx));
            int tint = light ? 0xFF0B57D0 : 0xFF4C9AFF;
            seek.setProgressTintList(ColorStateList.valueOf(tint));
            seek.setProgressBackgroundTintList(ColorStateList.valueOf(light ? 0x40000000 : 0xFF2B3646));
            LinearLayout.LayoutParams slp = new LinearLayout.LayoutParams(-1, dp(light ? 56 : 60));
            slp.topMargin = dp(2);
            container.addView(seek, slp);
            srSeeks[i] = seek;
            seek.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
                @Override public void onProgressChanged(SeekBar seekBar, int progress, boolean fromUser) {
                    if (srSync) return;
                    applySr(idx, progress, progress > 0);
                    if (fromUser) saveSwitches();
                    refreshSrUi();
                }
                @Override public void onStartTrackingTouch(SeekBar seekBar) { seek.setThumbActive(true); }
                @Override public void onStopTrackingTouch(SeekBar seekBar) { seek.setThumbActive(false); }
            });
        }
        refreshSwitchUi();
        refreshSrUi();
    }

    private void refreshSwitchUi() {
        for (int i = 0; i < SW_LABELS.length; i++) {
            boolean on = swOn(i);
            if (swBtnsSettings[i] != null) {
                swBtnsSettings[i].setText(swValue(i));
                styleSwitchButton(swBtnsSettings[i], on, false);
            }
            if (swBtnsPlay[i] != null) {
                swBtnsPlay[i].setText(swValue(i));
                styleSwitchButton(swBtnsPlay[i], on, true);
            }
        }
    }

    private void refreshSrUi() {
        srSync = true;
        try {
            for (int i = 0; i < 4; i++) {
                String label = SR_NAMES[i] + "：" + (srOn[i] ? "开" : "关");
                if (srSwitchSettings[i] != null) {
                    srSwitchSettings[i].setText(label);
                    styleSwitchButton(srSwitchSettings[i], srOn[i], false);
                }
                if (srSwitchPlay[i] != null) {
                    srSwitchPlay[i].setText(label);
                    styleSwitchButton(srSwitchPlay[i], srOn[i], true);
                }
                String val = srOn[i] ? (srPct[i] + "%") : "（关）";
                if (srValSettings[i] != null) srValSettings[i].setText(val);
                if (srValPlay[i] != null) srValPlay[i].setText(val);
                if (srSeekSettings[i] != null && srSeekSettings[i].getProgress() != srPct[i])
                    srSeekSettings[i].setProgress(srPct[i]);
                if (srSeekPlay[i] != null && srSeekPlay[i].getProgress() != srPct[i])
                    srSeekPlay[i].setProgress(srPct[i]);
            }
        } finally {
            srSync = false;
        }
    }

    // ---- 5 settings presets in the sub menu ----
    /** Serialise every live setting: sep, motion, occlusion, rate, modelGpu, debugFps, depthView, sr[on,pct]*4. */
    private String snapshotSettings() {
        StringBuilder sb = new StringBuilder();
        sb.append(separationTenths).append(',')
          .append(swMotion ? 1 : 0).append(',')
          .append(swOcclusion ? 1 : 0).append(',')
          .append(swRateHigh ? 1 : 0).append(',')
          .append(swModelGpu ? 1 : 0).append(',')
          .append(swDebugFps ? 1 : 0).append(',')
          .append(swDepthView ? 1 : 0);
        for (int i = 0; i < 4; i++) sb.append(',').append(srOn[i] ? 1 : 0).append(',').append(srPct[i]);
        return sb.toString();
    }

    private void savePreset(int i, String value) {
        presetData[i] = value;
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putString(PREF_PRESET + i, value).apply();
        refreshPresetUi();
        Log.i(TAG, "preset " + (i + 1) + " saved: " + value);
    }

    private void deletePreset(int i) {
        presetData[i] = null;
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().remove(PREF_PRESET + i).apply();
        refreshPresetUi();
        Log.i(TAG, "preset " + (i + 1) + " deleted");
    }

    private void onPresetSlotClick(int i) {
        if (presetData[i] == null) {
            // empty "+" slot: first tap stores the current live settings
            savePreset(i, snapshotSettings());
        } else {
            showPresetPopup(i);
        }
    }

    private void applyPreset(int i) {
        String s = presetData[i];
        if (s == null) return;
        try {
            String[] t = s.split(",");
            if (t.length < 15) return;
            int sep = Integer.parseInt(t[0]);
            swMotion = "1".equals(t[1]);
            swOcclusion = "1".equals(t[2]);
            swRateHigh = "1".equals(t[3]);
            boolean modelGpu = "1".equals(t[4]);
            swDebugFps = "1".equals(t[5]);
            swDepthView = "1".equals(t[6]);
            for (int k = 0; k < 4; k++) {
                boolean on = "1".equals(t[7 + 2 * k]);
                int pct = Integer.parseInt(t[8 + 2 * k]);
                applySr(k, pct, on);
            }
            applySeparationTenths(sep);
            saveSeparationTenths(sep);
            updateDepthRate();
            if (debugFpsView != null) debugFpsView.setVisibility(swDebugFps ? View.VISIBLE : View.GONE);
            if (modelGpu != swModelGpu) {
                swModelGpu = modelGpu;
                switchDepthModel(modelGpu);
            }
            saveSwitches();
            refreshSwitchUi();
            refreshSrUi();
            refreshPresetUi();
            Log.i(TAG, "preset " + (i + 1) + " applied: " + s);
        } catch (Throwable ex) {
            Log.e(TAG, "preset apply failed", ex);
        }
    }

    private void stylePresetButton(Button b, boolean saved) {
        if (b == null) return;
        GradientDrawable g = new GradientDrawable();
        g.setColor(saved ? 0xFF0B57D0 : 0x55FFFFFF);
        g.setCornerRadius(dp(12));
        g.setStroke(dp(1), saved ? 0xFF0B57D0 : 0xFF8FA3BF);
        b.setBackground(new RippleDrawable(ColorStateList.valueOf(0x55FFFFFF), g, null));
        b.setTextColor(saved ? 0xFFFFFFFF : 0xFF5B6675);
    }

    private void refreshPresetUi() {
        for (int i = 0; i < PRESET_SLOTS; i++) {
            Button b = presetBtns[i];
            if (b == null) continue;
            boolean saved = presetData[i] != null;
            b.setText(saved ? ("预设" + (i + 1)) : "+");
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, saved ? 15 : 26);
            stylePresetButton(b, saved);
        }
    }

    /** Popup for a saved slot: 应用 / 覆盖 / 删除; tapping the dimmed backdrop returns to the sub menu. */
    private void showPresetPopup(final int idx) {
        if (playOverlay == null) return;
        closePresetPopup();
        FrameLayout backdrop = new FrameLayout(this);
        backdrop.setBackgroundColor(0x66000000);
        backdrop.setClickable(true);
        backdrop.setOnClickListener(v -> closePresetPopup());

        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        GradientDrawable cbg = new GradientDrawable();
        cbg.setColor(0xFFFFFFFF);
        cbg.setCornerRadius(dp(18));
        cbg.setStroke(dp(1), 0xFFB9C6D6);
        card.setBackground(cbg);
        card.setPadding(dp(20), dp(16), dp(20), dp(16));
        card.setClickable(true); // taps inside the card must not dismiss it

        TextView title = new TextView(this);
        title.setText("预设 " + (idx + 1));
        title.setTextColor(0xFF151A21);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setGravity(Gravity.CENTER);
        card.addView(title, new LinearLayout.LayoutParams(-1, -2));

        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        String[] labels = {"应用", "覆盖", "删除"};
        for (int k = 0; k < 3; k++) {
            Button b = makeSwitchButton(labels[k], true);
            b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17);
            styleSwitchButton(b, k == 0, true);
            final int act = k;
            b.setOnClickListener(v -> {
                if (act == 0) applyPreset(idx);
                else if (act == 1) savePreset(idx, snapshotSettings());
                else deletePreset(idx);
                closePresetPopup();
            });
            LinearLayout.LayoutParams blp = new LinearLayout.LayoutParams(0, dp(52), 1f);
            if (k > 0) blp.leftMargin = dp(8);
            row.addView(b, blp);
        }
        LinearLayout.LayoutParams rowLp = new LinearLayout.LayoutParams(-1, -2);
        rowLp.topMargin = dp(12);
        card.addView(row, rowLp);

        FrameLayout.LayoutParams cardLp = new FrameLayout.LayoutParams(dp(320), -2);
        cardLp.gravity = Gravity.CENTER;
        backdrop.addView(card, cardLp);

        playOverlay.addView(backdrop, new FrameLayout.LayoutParams(-1, -1));
        presetPopup = backdrop;
    }

    private void closePresetPopup() {
        if (presetPopup != null && playOverlay != null) {
            playOverlay.removeView(presetPopup);
        }
        presetPopup = null;
    }

    private void toggleSwitch(int i) {
        switch (i) {
            case 0: swMotion = !swMotion; break;
            case 1: swOcclusion = !swOcclusion; break;
            case 2: swRateHigh = !swRateHigh; updateDepthRate(); break;
            case 3:
                swModelGpu = !swModelGpu;
                switchDepthModel(swModelGpu);
                break;
            case 4:
                swDebugFps = !swDebugFps;
                if (debugFpsView != null) {
                    debugFpsView.setVisibility(swDebugFps ? View.VISIBLE : View.GONE);
                }
                break;
            case 5:
                swDepthView = !swDepthView;
                break;
        }
        saveSwitches();
        refreshSwitchUi();
    }

    // ---- LAN web share ----
    private synchronized void startWebShare() {
        if (webServer == null || !webServer.isRunning()) {
            try {
                LanWebServer s = new LanWebServer(WEB_PORT);
                s.start();
                webServer = s;
                Log.i(TAG, "web share on: http://" + localIpAddress() + ":" + WEB_PORT + "/");
                publishSharePlaceholder();
            } catch (Throwable t) {
                Log.e(TAG, "web server start failed", t);
                webServer = null;
            }
        }
        syncWebShareUi();
    }

    /** Shown to web clients until the first raw window frames arrive. */
    private void publishSharePlaceholder() {
        try {
            LanWebServer srv = webServer;
            if (srv == null || !srv.isRunning()) return;
            android.graphics.Bitmap b = android.graphics.Bitmap.createBitmap(640, 360,
                    android.graphics.Bitmap.Config.ARGB_8888);
            android.graphics.Canvas c = new android.graphics.Canvas(b);
            c.drawColor(0xFF0D1117);
            android.graphics.Paint p = new android.graphics.Paint(android.graphics.Paint.ANTI_ALIAS_FLAG);
            p.setColor(0xFFCBD5E1);
            p.setTextSize(26f);
            p.setTextAlign(android.graphics.Paint.Align.CENTER);
            c.drawText("anyto3d 等待画面…", 320f, 172f, p);
            p.setTextSize(16f);
            p.setColor(0xFF7D8BA1);
            c.drawText("选中窗口后自动推送原始画面流", 320f, 204f, p);
            java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream(16384);
            b.compress(android.graphics.Bitmap.CompressFormat.JPEG, 80, bos);
            srv.publish(bos.toByteArray());
        } catch (Throwable t) {
            Log.w(TAG, "share placeholder failed: " + t);
        }
    }

    /** Main menu "画面共享": pick a window with the system chooser, then stream its raw picture. */
    private void onShareClicked() {
        if (chooserOpen || captureActive || capturePending) return;
        chooserOpen = true;
        try {
            MediaProjectionManager mpm =
                    (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
            startActivityForResult(
                    mpm.createScreenCaptureIntent(
                            android.media.projection.MediaProjectionConfig.createConfigForUserChoice()),
                    REQ_SHARE);
        } catch (Throwable t) {
            chooserOpen = false;
            Log.e(TAG, "cannot open share chooser", t);
            Toast.makeText(this, "无法打开窗口选择框", Toast.LENGTH_SHORT).show();
        }
    }

    /** Switch the share stream between native quality (原分辨率/30fps) and performance (800px/12fps). */
    private void setShareQuality(boolean perf) {
        if (sharePerfMode == perf) return;
        sharePerfMode = perf;
        getSharedPreferences(PREFS, MODE_PRIVATE).edit().putBoolean(PREF_SHARE_PERF, perf).apply();
        refreshShareQualityUi();
        Log.i(TAG, "share quality mode=" + (perf ? "性能" : "原生"));
    }

    private void refreshShareQualityUi() {
        if (shareNativeBtn != null) styleSwitchButton(shareNativeBtn, !sharePerfMode, false);
        if (sharePerfBtn != null) styleSwitchButton(sharePerfBtn, sharePerfMode, false);
        if (shareQualityDesc != null) {
            shareQualityDesc.setText(sharePerfMode
                    ? "当前：性能 · 最大 800px · 约 10fps · JPEG 75（省 CPU 与带宽）"
                    : "当前：原生 · 原始分辨率 · 30fps · JPEG 88（画质最好）");
        }
    }

    /** Status page while the raw share stream is running. */
    private void showShareStatusUi() {
        shareVisible = true;
        settingsVisible = false;
        hideGearAndSubMenu();
        uiHandler.removeCallbacks(gearWatchdog);
        if (menuView != null) menuView.setVisibility(View.GONE);
        if (settingsView != null) settingsView.setVisibility(View.GONE);
        if (playOverlay != null) playOverlay.setVisibility(View.GONE);
        if (shareView != null) shareView.setVisibility(View.VISIBLE);
        refreshShareQualityUi();
        syncWebShareUi();
    }

    private void closeShare() {
        shareVisible = false;
        if (shareView != null) shareView.setVisibility(View.GONE);
        if (!captureActive && menuView != null) menuView.setVisibility(View.VISIBLE);
    }

    private synchronized void stopWebShare() {
        LanWebServer s = webServer;
        webServer = null;
        if (s != null) {
            try { s.stop(); } catch (Throwable ignored) {}
        }
        Log.i(TAG, "web share off");
        syncWebShareUi();
    }

    /** First non-loopback IPv4 (wlan0 on Quest), for showing the URL to the user. */
    private String localIpAddress() {
        try {
            java.util.Enumeration<java.net.NetworkInterface> ifs =
                    java.net.NetworkInterface.getNetworkInterfaces();
            while (ifs != null && ifs.hasMoreElements()) {
                java.net.NetworkInterface ni = ifs.nextElement();
                if (!ni.isUp() || ni.isLoopback()) continue;
                java.util.Enumeration<java.net.InetAddress> addrs = ni.getInetAddresses();
                while (addrs.hasMoreElements()) {
                    java.net.InetAddress a = addrs.nextElement();
                    if (!a.isLoopbackAddress() && a instanceof java.net.Inet4Address)
                        return a.getHostAddress();
                }
            }
        } catch (Throwable ignored) {}
        return "127.0.0.1";
    }

    private void syncWebShareUi() {
        if (webUrlView == null) return;
        if (webShare && webServer != null) {
            webUrlView.setText("同一 Wi-Fi 下浏览器打开：\nhttp://" + localIpAddress() + ":" + WEB_PORT + "/");
            webUrlView.setVisibility(View.VISIBLE);
        } else if (webShare) {
            webUrlView.setText("服务启动失败：端口 " + WEB_PORT + " 可能被占用");
            webUrlView.setVisibility(View.VISIBLE);
        } else {
            webUrlView.setVisibility(View.GONE);
        }
    }

    /** Rebuild the depth interpreter on the depth thread so it never races with runDepth(). */
    private void switchDepthModel(final boolean preferGpu) {
        depthSwitching = true;
        depthPairs = null; // stop submitDepth while switching
        depthHandler.post(() -> {
            try { if (depthInterp != null) depthInterp.close(); } catch (Throwable ignored) {}
            try { if (gpuDelegate != null) gpuDelegate.close(); } catch (Throwable ignored) {}
            if (mnnHandle != 0) { MnnDepth.destroy(mnnHandle); mnnHandle = 0; }
            depthInterp = null; gpuDelegate = null;
            depthBytes = null; depthAt = 0; nextDepthDueNs = 0;
            resetStabilizer();
            synchronized (depthPairBusy) { depthPairBusy[0] = false; depthPairBusy[1] = false; }
            initDepth(preferGpu);
            updateDepthRate();
            depthSwitching = false;
            Log.i(TAG, "depth model switched to " + depthModelDesc());
            if (view != null && renderer != null) view.queueEvent(() -> renderer.resetDepthState());
        });
    }

    /** tenths = separation in 0.1% of frame width (3..15), Moonlight XR separation units. */
    private void applySeparationTenths(int tenths) {
        tenths = Math.max(SEP_MIN_TENTHS, Math.min(SEP_MAX_TENTHS, tenths));
        separationTenths = tenths;
        // k = eye * 0.012 * amount, full disparity = 1.2% * amount => amount = permille / 12
        parallaxAmount = tenths / 12f;
        if (sepValueText != null) {
            String tag;
            if (tenths == SEP_MIN_TENTHS) tag = "（舒适）";
            else if (tenths == SEP_DEFAULT_TENTHS) tag = "（均衡，默认）";
            else if (tenths == 9) tag = "（强）";
            else if (tenths == SEP_MAX_TENTHS) tag = "（上限）";
            else tag = "";
            sepValueText.setText(String.format(Locale.US, "%.1f%%%s", tenths / 10f, tag));
        }
        if (playSepValue != null) {
            String shortTag = tenths == SEP_MIN_TENTHS ? "舒适" : tenths == SEP_DEFAULT_TENTHS ? "均衡"
                    : tenths == 9 ? "强" : tenths == SEP_MAX_TENTHS ? "上限" : "";
            playSepValue.setText(String.format(Locale.US, "%.1f%%%s", tenths / 10f,
                    shortTag.isEmpty() ? "" : " · " + shortTag));
        }
        int progress = tenths - SEP_MIN_TENTHS;
        sepSync = true;
        try {
            if (sepSeek != null && sepSeek.getProgress() != progress) sepSeek.setProgress(progress);
            if (playSepSeek != null && playSepSeek.getProgress() != progress) playSepSeek.setProgress(progress);
        } finally {
            sepSync = false;
        }
    }

    // ---- in-playback gear / secondary menu visibility ----
    private void showGear(boolean animate) {
        if (!captureActive || gearView == null) return;
        if (gearView.getVisibility() != View.VISIBLE) {
            gearView.animate().cancel();
            gearView.setVisibility(View.VISIBLE);
            if (animate) {
                gearView.setAlpha(0f);
                gearView.setScaleX(0.86f);
                gearView.setScaleY(0.86f);
                gearView.animate().alpha(1f).scaleX(1f).scaleY(1f)
                        .setDuration(120)
                        .setInterpolator(new DecelerateInterpolator())
                        .start();
            } else {
                gearView.setAlpha(1f);
                gearView.setScaleX(1f);
                gearView.setScaleY(1f);
            }
        }
    }

    private void hideGearAndSubMenu() {
        closePresetPopup();
        if (subMenu != null) {
            subMenu.animate().cancel();
            subMenu.setVisibility(View.GONE);
        }
        if (gearView != null) {
            gearView.animate().cancel();
            gearView.setVisibility(View.GONE);
        }
    }

    private void toggleSubMenu() {
        if (!captureActive || subMenu == null) return;
        long now = System.nanoTime();
        if (now - lastMenuToggleNs < 120_000_000L) return;
        lastMenuToggleNs = now;
        if (subMenu.getVisibility() == View.VISIBLE) {
            closePresetPopup();
            subMenu.animate().cancel();
            subMenu.setVisibility(View.GONE);
        } else {
            applySeparationTenths(separationTenths);
            subMenu.animate().cancel();
            subMenu.setAlpha(0f);
            subMenu.setVisibility(View.VISIBLE);
            subMenu.animate().alpha(1f).setDuration(110).start();
        }
    }

    private boolean isConfirmKey(int code) {
        return code == KeyEvent.KEYCODE_BUTTON_A || code == KeyEvent.KEYCODE_DPAD_CENTER
                || code == KeyEvent.KEYCODE_ENTER || code == KeyEvent.KEYCODE_NUMPAD_ENTER
                || code == KeyEvent.KEYCODE_BUTTON_1;
    }

    private boolean isPointerOnGear() {
        if (Float.isNaN(lastPointerX) || Float.isNaN(lastPointerY) || gearView == null) return false;
        int[] loc = new int[2];
        gearView.getLocationOnScreen(loc);
        return lastPointerX >= loc[0] && lastPointerX <= loc[0] + gearView.getWidth()
                && lastPointerY >= loc[1] && lastPointerY <= loc[1] + gearView.getHeight();
    }

    private boolean isSubMenuOpen() {
        return subMenu != null && subMenu.getVisibility() == View.VISIBLE;
    }

    private boolean isPointerInsideWindow(float rawX, float rawY) {
        View v = view != null ? view : playOverlay;
        if (v == null || v.getWidth() <= 0) return false;
        int[] loc = new int[2];
        v.getLocationOnScreen(loc);
        return rawX >= loc[0] && rawX <= loc[0] + v.getWidth()
                && rawY >= loc[1] && rawY <= loc[1] + v.getHeight();
    }

    @Override public boolean dispatchGenericMotionEvent(MotionEvent ev) {
        if (captureActive && playOverlay != null) {
            int action = ev.getActionMasked();
            if (action == MotionEvent.ACTION_HOVER_ENTER || action == MotionEvent.ACTION_HOVER_MOVE) {
                lastPointerX = ev.getRawX();
                lastPointerY = ev.getRawY();
                lastPointerActiveNs = System.nanoTime();
                showGear(true);
            } else if (action == MotionEvent.ACTION_HOVER_EXIT) {
                // Ignore synthetic hover-exit from trigger clicks; the watchdog hides the gear
                // 3 s after the pointer actually leaves our window (stops generating hover events).
            }
        }
        return super.dispatchGenericMotionEvent(ev);
    }

    @Override public boolean dispatchTouchEvent(MotionEvent ev) {
        if (captureActive && playOverlay != null) {
            int action = ev.getActionMasked();
            if (action == MotionEvent.ACTION_DOWN) {
                touchActive = true;
                lastPointerX = ev.getRawX();
                lastPointerY = ev.getRawY();
                lastPointerActiveNs = System.nanoTime();
                showGear(true);
            } else if (action == MotionEvent.ACTION_MOVE) {
                lastPointerX = ev.getRawX();
                lastPointerY = ev.getRawY();
                lastPointerActiveNs = System.nanoTime();
                showGear(true);
            } else if (action == MotionEvent.ACTION_UP || action == MotionEvent.ACTION_CANCEL) {
                touchActive = false;
            }
        }
        return super.dispatchTouchEvent(ev);
    }

    @Override public boolean dispatchKeyEvent(KeyEvent event) {
        if (captureActive && event.getAction() == KeyEvent.ACTION_DOWN
                && event.getRepeatCount() == 0
                && gearView != null && gearView.getVisibility() == View.VISIBLE
                && isConfirmKey(event.getKeyCode())
                && isPointerOnGear()) {
            toggleSubMenu();
            return true;
        }
        return super.dispatchKeyEvent(event);
    }

    private void onStartClicked() {
        if (chooserOpen || captureActive || capturePending) return;
        shareCapture = false;
        chooserOpen = true;
        try {
            MediaProjectionManager mpm =
                    (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
            // Android 14: user-choice config lets the user pick "a single app" in the consent dialog.
            startActivityForResult(
                    mpm.createScreenCaptureIntent(
                            android.media.projection.MediaProjectionConfig.createConfigForUserChoice()),
                    REQ);
        } catch (Throwable t) {
            chooserOpen = false;
            Log.e(TAG, "cannot open capture chooser", t);
            Toast.makeText(this, "无法打开窗口选择框", Toast.LENGTH_SHORT).show();
        }
    }

    private void openSettings() {
        if (settingsView == null) return;
        loadSettings();
        settingsVisible = true;
        shareVisible = false;
        hideGearAndSubMenu();
        uiHandler.removeCallbacks(gearWatchdog);
        if (menuView != null) menuView.setVisibility(View.GONE);
        if (shareView != null) shareView.setVisibility(View.GONE);
        if (playOverlay != null) playOverlay.setVisibility(View.GONE);
        settingsView.setVisibility(View.VISIBLE);
    }

    /** Leave the settings page: back to playback overlay if capturing, otherwise to the main menu. */
    private void closeSettings() {
        settingsVisible = false;
        if (settingsView != null) settingsView.setVisibility(View.GONE);
        if (captureActive) {
            if (menuView != null) menuView.setVisibility(View.GONE);
            if (playOverlay != null) playOverlay.setVisibility(View.VISIBLE);
            if (debugFpsView != null) debugFpsView.setVisibility(swDebugFps ? View.VISIBLE : View.GONE);
            lastPointerActiveNs = System.nanoTime();
            uiHandler.removeCallbacks(gearWatchdog);
            uiHandler.postDelayed(gearWatchdog, 500);
        } else {
            if (playOverlay != null) playOverlay.setVisibility(View.GONE);
            if (menuView != null) menuView.setVisibility(View.VISIBLE);
        }
    }

    private void onExitClicked() {
        captureActive = false;
        capturePending = false;
        shareCapture = false;
        uiHandler.removeCallbacksAndMessages(null);
        stopCaptureResources();
        if (webShare || webServer != null) {
            webShare = false;
            stopWebShare();
        }
        finishAndRemoveTask();
    }

    private void showMenuUi() {
        settingsVisible = false;
        shareVisible = false;
        lastPointerX = Float.NaN;
        lastPointerY = Float.NaN;
        uiHandler.removeCallbacks(gearWatchdog);
        if (debugFpsView != null) debugFpsView.setVisibility(View.GONE);
        if (captureHintView != null) captureHintView.setVisibility(View.GONE);
        if (gearView != null) gearView.animate().cancel();
        hideGearAndSubMenu();
        if (debugFpsView != null) debugFpsView.setVisibility(View.GONE);
        if (playOverlay != null) playOverlay.setVisibility(View.GONE);
        if (settingsView != null) settingsView.setVisibility(View.GONE);
        if (shareView != null) shareView.setVisibility(View.GONE);
        if (menuView != null) menuView.setVisibility(View.VISIBLE);
        if (view != null) {
            view.setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
            if (renderer != null) view.queueEvent(() -> renderer.resetState());
            view.requestRender();
        }
    }

    private void showCaptureUi() {
        settingsVisible = false;
        shareVisible = false;
        lastPointerX = Float.NaN;
        lastPointerY = Float.NaN;
        if (gearView != null) gearView.animate().cancel();
        hideGearAndSubMenu();
        if (menuView != null) menuView.setVisibility(View.GONE);
        if (settingsView != null) settingsView.setVisibility(View.GONE);
        if (shareView != null) shareView.setVisibility(View.GONE);
        if (playOverlay != null) playOverlay.setVisibility(View.VISIBLE);
        if (debugFpsView != null) debugFpsView.setVisibility(swDebugFps ? View.VISIBLE : View.GONE);
        captureHintDismissed = false;
        nonBlackStreak = 0;
        lastPointerActiveNs = System.nanoTime();
        uiHandler.removeCallbacks(gearWatchdog);
        uiHandler.postDelayed(gearWatchdog, 500);
        if (captureHintView != null) captureHintView.setVisibility(View.VISIBLE);
        pendingBitmap = null;
        prevTime = 0;
        pendingTime = 0;
        frames = 0;
        contentAspect = 0f;
        if (view != null) {
            view.setVisibility(View.VISIBLE);
            if (renderer != null) view.queueEvent(() -> renderer.resetState());
            view.requestRender();
        }
    }

    private void returnToMenu(String reason) {
        if (!captureActive && !capturePending) {
            showMenuUi();
            return;
        }
        Log.i(TAG, "returnToMenu: " + reason);
        captureActive = false;
        capturePending = false;
        captureSeenVisible = false;
        captureContentVisible = false;
        boolean wasShare = shareCapture;
        shareCapture = false;
        uiHandler.removeCallbacks(hiddenReturn);
        stopCaptureResources();
        if (wasShare || webShare) {
            webShare = false;
            stopWebShare();
            Log.i(TAG, "share capture stopped");
        }
        showMenuUi();
    }

    @Override public void onBackPressed() {
        if (shareVisible) {
            returnToMenu("share back");
            return;
        }
        if (settingsVisible) {
            closeSettings();
            return;
        }
        if (captureActive || capturePending) {
            returnToMenu("back pressed");
            return;
        }
        super.onBackPressed();
    }

    /** Release capture + depth resources; safe to call repeatedly and from any of our own threads. */
    private void stopCaptureResources() {
        uiHandler.removeCallbacks(hiddenReturn);
        uiHandler.removeCallbacks(gearWatchdog);
        if (captureHintView != null) captureHintView.setVisibility(View.GONE);
        if (reader != null) {
            try { reader.setOnImageAvailableListener(null, null); } catch (Throwable ignored) {}
        }
        if (vd != null) { try { vd.release(); } catch (Throwable ignored) {} vd = null; }
        if (projection != null) {
            try { projection.unregisterCallback(projectionCallback); } catch (Throwable ignored) {}
            try { projection.stop(); } catch (Throwable ignored) {}
            projection = null;
        }
        if (reader != null) { try { reader.close(); } catch (Throwable ignored) {} reader = null; }
        android.os.HandlerThread it = imageThread;
        imageThread = null; imageHandler = null;
        if (it != null) {
            it.quitSafely();
            try { it.join(300); } catch (InterruptedException ignored) {}
        }
        android.os.HandlerThread dt = depthThread;
        depthThread = null; depthHandler = null;
        if (dt != null) {
            dt.quitSafely();
            try { dt.join(800); } catch (InterruptedException ignored) {}
        }
        pendingBitmap = null;
        prevTime = 0;
        pendingTime = 0;
        frames = 0;
        contentAspect = 0f;
        depthBytes = null;
        depthAt = 0;
        depthTau = null; depthTauValid = false;
        rangeValid = false;
        depthPairs = null;
        depthScaled = null; depthPx = null; depthInFloats = null;
        nextDepthDueNs = 0;
        lastCbNs = 0;
        statDepthInferNs = 0; statDepthRuns = 0; depthLogSeq = 0;
        if (depthInterp != null) { try { depthInterp.close(); } catch (Throwable ignored) {} depthInterp = null; }
        if (gpuDelegate != null) { try { gpuDelegate.close(); } catch (Throwable ignored) {} gpuDelegate = null; }
        depthOnGpu = false;
        try { stopService(new Intent(this, CaptureFgService.class)); } catch (Throwable ignored) {}
        if (renderer != null && view != null) view.queueEvent(() -> renderer.resetState());
    }

    /** Downscale-probe the new capture frame against the previous one; true when almost nothing changed. */
    private boolean probeFrameStatic(Bitmap bmp) {
        try {
            if (frameProbe == null) {
                frameProbe = Bitmap.createBitmap(PROBE_W, PROBE_H, Bitmap.Config.ARGB_8888);
                frameProbeCanvas = new Canvas(frameProbe);
                frameProbePaint = new Paint();
                frameProbePaint.setFilterBitmap(true);
                frameProbePrev = new int[PROBE_W * PROBE_H];
            }
            frameProbeCanvas.drawBitmap(bmp, null, new Rect(0, 0, PROBE_W, PROBE_H), frameProbePaint);
            frameProbe.getPixels(frameProbePx, 0, PROBE_W, 0, 0, PROBE_W, PROBE_H);
            int changed = 0;
            for (int i = 0; i < frameProbePx.length; i++) {
                int a = frameProbePx[i], b = frameProbePrev[i];
                int dr = ((a >> 16) & 0xff) - ((b >> 16) & 0xff);
                int dg = ((a >> 8) & 0xff) - ((b >> 8) & 0xff);
                int db = (a & 0xff) - (b & 0xff);
                if (dr < 0) dr = -dr;
                if (dg < 0) dg = -dg;
                if (db < 0) db = -db;
                if (dr + dg + db > 18) changed++;
            }
            System.arraycopy(frameProbePx, 0, frameProbePrev, 0, frameProbePx.length);
            return changed <= 1;
        } catch (Throwable t) {
            return false;
        }
    }

    private void beginProjection(int code, Intent data) {
        MediaProjectionManager mpm =
                (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
        projection = mpm.getMediaProjection(code, data);
        if (projection == null) {
            Log.w(TAG, "getMediaProjection returned null");
            returnToMenu("getMediaProjection null");
            return;
        }
        projection.registerCallback(projectionCallback, uiHandler);
        capturePending = false;
        if (!shareCapture) view.setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
        Log.i(TAG, "projection starting mode=" + (shareCapture ? "share(raw)" : "3d"));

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
        if (!shareCapture) {
            depthThread = new android.os.HandlerThread("smDepth");
            depthThread.start();
            depthHandler = new android.os.Handler(depthThread.getLooper());
        }
        reader.setOnImageAvailableListener(r -> {
            if (!captureActive) return;
            Image img = null;
            try {
                img = r.acquireLatestImage();
                if (img == null) return;
                captureSeenVisible = true;
                captureContentVisible = true;
                // performance quality mode: only accept ~12 frames/s, skip the rest before decoding
                if (shareCapture && sharePerfMode) {
                    long nowAcc = System.currentTimeMillis();
                    if (nowAcc - lastSharePerfAcceptMs < 80) return;
                    lastSharePerfAcceptMs = nowAcc;
                }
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
                if (shareCapture) {
                    // raw screen-share mode: push the selected window's original picture to the LAN server
                    pendingTime = System.currentTimeMillis();
                    publishRawShareFrame(bmp);
                    if (frames % 60 == 0) Log.i(TAG, "share frames=" + frames);
                    statFrames++;
                    return;
                }
                frameNearlyStatic = probeFrameStatic(bmp);
                pendingBitmap = bmp;
                if (!captureHintDismissed) {
                    if (!isBlackBitmap(bmp)) {
                        if (++nonBlackStreak >= NON_BLACK_CONFIRM) {
                            captureHintDismissed = true;
                            uiHandler.post(() -> {
                                if (captureHintView != null) captureHintView.setVisibility(View.GONE);
                            });
                        }
                    } else {
                        nonBlackStreak = 0;
                    }
                }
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
        if (!shareCapture) {
            initDepth(swModelGpu);
            updateDepthRate();
        }
    }

    // ---- raw screen-share frame producer (image callback thread) ----
    private Bitmap shareOutBmp;
    private final android.graphics.Paint sharePaint =
            new android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG);
    private final android.graphics.Rect shareSrcRect = new android.graphics.Rect();
    private final android.graphics.Rect shareDstRect = new android.graphics.Rect();
    private final java.io.ByteArrayOutputStream shareBaos = new java.io.ByteArrayOutputStream(1 << 20);
    private int shareErrCnt = 0;
    private long shareEncNs = 0;
    private int shareEncCount = 0;
    private long shareLogAtMs = 0;
    private int shareLogFrames = 0;

    /** Crop the letterboxed window content and publish every captured frame at native resolution
     *  (full frame rate, JPEG quality 88). No downscale, no frame skipping. */
    private void publishRawShareFrame(Bitmap bmp) {
        try {
            LanWebServer srv = webServer;
            if (srv == null || !srv.isRunning()) return;
            int bw = bmp.getWidth(), bh = bmp.getHeight();
            float ca = contentAspect;
            float capAspect = (float) CAP_W / (float) CAP_H;
            float cropUw = 1f, cropVh = 1f, cropX = 0f, cropY = 0f;
            if (ca > 0.1f && ca < 10f && Math.abs(ca - capAspect) >= 0.005f) {
                if (ca > capAspect) { cropVh = capAspect / ca; cropY = (1f - cropVh) * 0.5f; }
                else { cropUw = ca / capAspect; cropX = (1f - cropUw) * 0.5f; }
            }
            int sx = Math.round(cropX * bw), sy = Math.round(cropY * bh);
            int sw = Math.max(1, Math.round(cropUw * bw)), sh = Math.max(1, Math.round(cropVh * bh));
            boolean perf = sharePerfMode;
            int ow = sw, oh = sh;
            if (perf) {
                float scale = Math.min(1f, 800f / Math.max(sw, sh));
                ow = Math.max(2, Math.round(sw * scale));
                oh = Math.max(2, Math.round(sh * scale));
            }
            Bitmap src = bmp;
            if (ow != bw || oh != bh || sx != 0 || sy != 0) {
                if (shareOutBmp == null || shareOutBmp.getWidth() != ow || shareOutBmp.getHeight() != oh)
                    shareOutBmp = Bitmap.createBitmap(ow, oh, Bitmap.Config.ARGB_8888);
                android.graphics.Canvas c = new android.graphics.Canvas(shareOutBmp);
                shareSrcRect.set(sx, sy, sx + sw, sy + sh);
                shareDstRect.set(0, 0, ow, oh);
                c.drawBitmap(bmp, shareSrcRect, shareDstRect, sharePaint);
                src = shareOutBmp;
            }
            long t0 = System.nanoTime();
            shareBaos.reset();
            src.compress(Bitmap.CompressFormat.JPEG, perf ? 75 : 88, shareBaos);
            byte[] jpeg = shareBaos.toByteArray();
            shareEncNs += System.nanoTime() - t0;
            shareEncCount++;
            srv.publish(jpeg);
            long now = System.currentTimeMillis();
            shareLogFrames++;
            if (shareLogAtMs == 0) shareLogAtMs = now;
            if (now - shareLogAtMs >= 2000) {
                Log.i(TAG, String.format("share stream[%s] %dx%d %.1f fps jpeg=%dKB enc=%.1fms",
                        perf ? "性能" : "原生", ow, oh, shareLogFrames * 1000f / (now - shareLogAtMs),
                        jpeg.length / 1024, shareEncNs / 1e6 / Math.max(1, shareEncCount)));
                shareLogAtMs = now; shareLogFrames = 0; shareEncNs = 0; shareEncCount = 0;
            }
        } catch (Throwable t) {
            if ((shareErrCnt++ % 100) == 0) Log.e(TAG, "share frame failed", t);
        }
    }

    private void statLog() {
        long now = System.currentTimeMillis();
        if (now - statAt < 2000) return;
        int f = statFrames, d = statDraws;
        String s = String.format("STAT %.1fs frames=%d fps=%.1f draws=%d "
                        + "dps=%.1f dinfer=%.1fms occ=%d mok=%d muse=%d/%d sr=%d%d%d%d sw=%d%d%d%d%d cb=%.2fms depth=%.2fms draw=%.2fms motion=%.2fms",
                (now - statAt) / 1000.0, f, f * 1000.0 / (now - statAt), d,
                statDepthRuns * 1000.0 / (now - statAt),
                statDepthRuns == 0 ? 0 : statDepthInferNs / 1e6 / statDepthRuns,
                renderer != null && renderer.isOcclusionOn() ? 1 : 0,
                renderer != null && renderer.isMotionOn() ? 1 : 0,
                statMotionUsed, d, srOn[0] ? srPct[0] : 0, srOn[1] ? srPct[1] : 0, srOn[2] ? srPct[2] : 0,
                srOn[3] ? srPct[3] : 0,
                swMotion ? 1 : 0, swOcclusion ? 1 : 0, swRateHigh ? 1 : 0, swModelGpu ? 1 : 0,
                swDebugFps ? 1 : 0,
                f == 0 ? 0 : statCbNs / 1e6 / f,
                f == 0 ? 0 : statDepthNs / 1e6 / f,
                d == 0 ? 0 : statDrawNs / 1e6 / d,
                d == 0 ? 0 : statMotionNs / 1e6 / d);
        Log.i(TAG, s);
        final float depthFps = statDepthRuns * 1000.0f / (now - statAt);
        final float finalFps = d * 1000.0f / (now - statAt);
        uiHandler.post(() -> {
            if (debugFpsView != null) {
                debugFpsView.setText(String.format(Locale.US,
                        "深度图 %.1f/s\n最终帧 %.1f/s", depthFps, finalFps));
            }
        });
        statAt = now; statFrames = 0; statDraws = 0; statMotionUsed = 0; statDepthRuns = 0; statDepthInferNs = 0;
        statCbNs = 0; statDepthNs = 0; statDrawNs = 0;
        statMotionNs = 0;
    }

    // ---- depth: zipdepth TFLite (moonlight XR model) ----
    /** Load the depth model on a startup background thread and run a dummy inference to
     *  precompile GPU kernels / fill the LiteRT kernel cache before capture begins. */
    private void startDepthWarmup() {
        final boolean preferGpu = swModelGpu;
        new Thread(() -> {
            org.tensorflow.lite.Interpreter interp = null;
            org.tensorflow.lite.gpu.GpuDelegate delegate = null;
            long mnn = 0;
            int engine = ENGINE_TFLITE;
            boolean gpu = false;
            int w = 256, h = 256;
            try {
                if (preferGpu) {
                    java.nio.MappedByteBuffer mb = mapGpuDepthModel();
                    org.tensorflow.lite.Interpreter.Options opts =
                            new org.tensorflow.lite.Interpreter.Options();
                    org.tensorflow.lite.gpu.GpuDelegateFactory.Options g =
                            new org.tensorflow.lite.gpu.GpuDelegateFactory.Options()
                                    .setPrecisionLossAllowed(true)
                                    .setInferencePreference(
                                            org.tensorflow.lite.gpu.GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED);
                    try {
                        java.io.File cache = new java.io.File(getCacheDir(), "depth_gpu_cache");
                        if (!cache.isDirectory()) cache.mkdirs();
                        g.setSerializationParams(cache.getAbsolutePath(), "depth512-" + mb.capacity());
                    } catch (Throwable ig) { Log.w(TAG, "warmup gpu cache params: " + ig); }
                    delegate = new org.tensorflow.lite.gpu.GpuDelegate(g);
                    opts.addDelegate(delegate);
                    interp = new org.tensorflow.lite.Interpreter(mb, opts);
                    gpu = true; w = 512; h = 288;
                } else {
                    // CPU route: Thru3D's ZipDepth 320x192 fp16 on MNN (2 threads), TFLite 256 int8 fallback.
                    mnn = openMnnCpu();
                    if (mnn != 0) {
                        engine = ENGINE_MNN; w = DEPTH_W_CPU; h = DEPTH_H_CPU;
                    } else {
                        org.tensorflow.lite.Interpreter.Options opts =
                                new org.tensorflow.lite.Interpreter.Options().setNumThreads(2);
                        interp = new org.tensorflow.lite.Interpreter(mapAsset("zipdepth_256_int8dr.tflite"), opts);
                    }
                }
                int n = w * h;
                long t0 = System.nanoTime();
                if (engine == ENGINE_MNN) {
                    float[] in = new float[n * 3], out = new float[n];
                    for (int i = 0; i < 2; i++) {
                        int rc = MnnDepth.run(mnn, in, out);
                        if (rc != 0) throw new RuntimeException("MNN warmup rc=" + rc);
                    }
                    Log.i(TAG, "depth warmup " + w + "x" + h + " MNN CPU done in "
                            + ((System.nanoTime() - t0) / 1e6) + "ms");
                } else {
                    java.nio.ByteBuffer in = java.nio.ByteBuffer.allocateDirect(n * 3 * 4)
                            .order(java.nio.ByteOrder.nativeOrder());
                    java.nio.ByteBuffer out = java.nio.ByteBuffer.allocateDirect(n * 4)
                            .order(java.nio.ByteOrder.nativeOrder());
                    for (int i = 0; i < 2; i++) { in.rewind(); out.rewind(); interp.run(in, out); }
                    Log.i(TAG, "depth warmup " + w + "x" + h + (gpu ? " GPU" : " CPU")
                            + " done in " + ((System.nanoTime() - t0) / 1e6) + "ms");
                }
                warmInterp = interp; warmDelegate = delegate; warmMnnHandle = mnn;
                warmOnGpu = gpu; warmW = w; warmH = h; warmEngine = engine;
            } catch (Throwable t) {
                Log.w(TAG, "depth warmup failed", t);
                try { if (interp != null) interp.close(); } catch (Throwable ignored) {}
                try { if (delegate != null) delegate.close(); } catch (Throwable ignored) {}
                if (mnn != 0) MnnDepth.destroy(mnn);
            }
        }, "smWarmup").start();
    }

    /** Extract the bundled MNN model to a real file (MNN reads a path) and create a 2-thread CPU session. */
    private long openMnnCpu() {
        try {
            long len;
            try (android.content.res.AssetFileDescriptor afd = getAssets().openFd("zipdepth_320x192_fp16.mnn")) {
                len = afd.getLength();
            }
            java.io.File f = new java.io.File(getFilesDir(), "zipdepth_320x192_fp16.mnn");
            if (!f.isFile() || f.length() != len) {
                try (java.io.InputStream is = getAssets().open("zipdepth_320x192_fp16.mnn");
                     java.io.FileOutputStream os = new java.io.FileOutputStream(f)) {
                    byte[] buf = new byte[1 << 16];
                    int r;
                    while ((r = is.read(buf)) > 0) os.write(buf, 0, r);
                }
            }
            long h = MnnDepth.create(f.getAbsolutePath(), 2);
            if (h == 0) Log.e(TAG, "MnnDepth create failed");
            return h;
        } catch (Throwable t) {
            Log.e(TAG, "MNN CPU init failed", t);
            return 0;
        }
    }

    /** GPU depth model asset: EdgePad (Moonlight XR 0.5 default), ZipDepth as fallback. */
    private java.nio.MappedByteBuffer mapGpuDepthModel() throws Exception {
        try {
            return mapAsset("edgepad_512x288_fp16.tflite");
        } catch (Throwable t) {
            Log.w(TAG, "edgepad model unavailable, falling back to zipdepth: " + t);
            return mapAsset("zipdepth_512x288_fp16.tflite");
        }
    }

    /** Fresh LiteRT GPU session on the 512x288 fp16 model; false on failure (caller falls back to CPU). */
    private boolean openGpuDepth() {
        try {
            java.nio.MappedByteBuffer mb = mapGpuDepthModel();
            org.tensorflow.lite.Interpreter.Options opts =
                    new org.tensorflow.lite.Interpreter.Options();
            org.tensorflow.lite.gpu.GpuDelegateFactory.Options gpu =
                    new org.tensorflow.lite.gpu.GpuDelegateFactory.Options()
                            .setPrecisionLossAllowed(true)
                            .setInferencePreference(
                                    org.tensorflow.lite.gpu.GpuDelegateFactory.Options.INFERENCE_PREFERENCE_SUSTAINED_SPEED);
            try {
                java.io.File cache = new java.io.File(getCacheDir(), "depth_gpu_cache");
                if (!cache.isDirectory()) cache.mkdirs();
                gpu.setSerializationParams(cache.getAbsolutePath(), "depth512-" + mb.capacity());
            } catch (Throwable ig) { Log.w(TAG, "gpu cache params: " + ig); }
            gpuDelegate = new org.tensorflow.lite.gpu.GpuDelegate(gpu);
            opts.addDelegate(gpuDelegate);
            depthInterp = new org.tensorflow.lite.Interpreter(mb, opts);
            depthOnGpu = true;
            depthEngine = ENGINE_TFLITE;
            DEPTH_W = 512; DEPTH_H = 288;
            Log.i(TAG, "depth 512x288 GPU delegate ok, in="
                    + java.util.Arrays.toString(depthInterp.getInputTensor(0).shape()));
            return true;
        } catch (Throwable tg) {
            Log.e(TAG, "GPU delegate 512 failed, falling back to CPU", tg);
            try { if (gpuDelegate != null) gpuDelegate.close(); } catch (Throwable ignored) {}
            gpuDelegate = null; depthInterp = null;
            return false;
        }
    }

    /** TFLite 256x256 int8 CPU session (last-resort fallback when MNN is unavailable). */
    private boolean openTfliteCpu256() {
        try {
            org.tensorflow.lite.Interpreter.Options opts =
                    new org.tensorflow.lite.Interpreter.Options().setNumThreads(2);
            depthInterp = new org.tensorflow.lite.Interpreter(mapAsset("zipdepth_256_int8dr.tflite"), opts);
            depthEngine = ENGINE_TFLITE; depthOnGpu = false;
            DEPTH_W = 256; DEPTH_H = 256;
            Log.i(TAG, "depth 256x256 TFLite CPU ok");
            return true;
        } catch (Throwable t) {
            Log.e(TAG, "depth CPU init failed", t);
            return false;
        }
    }

    /** Reuse a warmed-up interpreter/delegate/session so capture start avoids kernel compilation. */
    private void initDepth(boolean preferGpu) {
        if (preferGpu && warmInterp != null && warmOnGpu) {
            depthInterp = warmInterp; gpuDelegate = warmDelegate;
            depthOnGpu = true; depthEngine = ENGINE_TFLITE;
            DEPTH_W = warmW; DEPTH_H = warmH;
            warmInterp = null; warmDelegate = null; warmMnnHandle = 0;
            Log.i(TAG, "depth reused from warmup " + DEPTH_W + "x" + DEPTH_H + " GPU");
            updateDepthRate(); allocateDepthBuffers();
            return;
        }
        if (preferGpu && openGpuDepth()) {
            updateDepthRate(); allocateDepthBuffers();
            return;
        }
        // ---- CPU route ----
        if (!preferGpu && warmEngine == ENGINE_MNN && warmMnnHandle != 0) {
            mnnHandle = warmMnnHandle; warmMnnHandle = 0;
            depthInterp = null; gpuDelegate = null;
            depthOnGpu = false; depthEngine = ENGINE_MNN;
            DEPTH_W = DEPTH_W_CPU; DEPTH_H = DEPTH_H_CPU;
            Log.i(TAG, "depth reused from warmup 320x192 MNN CPU");
            updateDepthRate(); allocateDepthBuffers();
            return;
        }
        if (!preferGpu && warmInterp != null && !warmOnGpu && warmEngine == ENGINE_TFLITE) {
            depthInterp = warmInterp; warmInterp = null;
            gpuDelegate = null; depthOnGpu = false; depthEngine = ENGINE_TFLITE;
            DEPTH_W = warmW; DEPTH_H = warmH;
            Log.i(TAG, "depth reused from warmup " + DEPTH_W + "x" + DEPTH_H + " TFLite CPU");
            updateDepthRate(); allocateDepthBuffers();
            return;
        }
        // Thru3D route: ZipDepth 320x192 fp16 on MNN, 2 CPU threads
        long m = openMnnCpu();
        if (m != 0) {
            mnnHandle = m; depthInterp = null; gpuDelegate = null;
            depthOnGpu = false; depthEngine = ENGINE_MNN;
            DEPTH_W = DEPTH_W_CPU; DEPTH_H = DEPTH_H_CPU;
            Log.i(TAG, "depth 320x192 MNN CPU ok");
            updateDepthRate(); allocateDepthBuffers();
            return;
        }
        if (openTfliteCpu256()) {
            updateDepthRate(); allocateDepthBuffers();
        }
    }

    private String depthModelDesc() {
        return depthEngine == ENGINE_MNN ? "320x192 MNN CPU"
                : (depthOnGpu ? "512x288 EdgePad GPU" : "256x256 TFLite CPU");
    }

    private void allocateDepthBuffers() {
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
        resetStabilizer();
    }

    /** Reset the depth temporal filters (new model / new capture). */
    private void resetStabilizer() {
        depthTau = null;
        depthTauValid = false;
        rangeValid = false;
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
        if (depthSwitching || depthPairs == null) return;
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
        final DepthPair[] pairs = depthPairs; // capture so model switch nulling depthPairs can't NPE here
        depthHandler.post(() -> {
            try { if (pairs != null && pairs[s] != null) runDepth(bmp, pairs[s]); }
            finally { synchronized (depthPairBusy) { depthPairBusy[s] = false; } }
        });
    }

    /** Run the depth model on the latest captured bitmap (downscaled to DEPTH_W x DEPTH_H). */
    private void runDepth(Bitmap bmp, DepthPair pair) {
        if (depthSwitching || pair == null) return;
        int engine = depthEngine;
        long mnn = mnnHandle;
        if (engine == ENGINE_TFLITE && depthInterp == null) return;
        if (engine == ENGINE_MNN && mnn == 0) return;
        if (pair.raw == null || pair.raw.length != DEPTH_W * DEPTH_H) return; // model was switched
        try {
            long tp0 = System.nanoTime();
            int w = DEPTH_W, h = DEPTH_H, n = w * h;
            if (depthScaled == null || depthScaled.getWidth() != w || depthScaled.getHeight() != h)
                depthScaled = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
            android.graphics.Canvas c = new android.graphics.Canvas(depthScaled);
            android.graphics.Paint pt = new android.graphics.Paint();
            pt.setFilterBitmap(true);
            c.drawBitmap(bmp, null, new android.graphics.Rect(0, 0, w, h), pt);
            int[] px = depthPx;
            depthScaled.getPixels(px, 0, w, 0, 0, w, h);
            long tp1 = System.nanoTime();
            float[] ff = depthInFloats;
            float[] raw = pair.raw;
            if (engine == ENGINE_MNN) {
                // Thru3D ZipDepth 320x192 fp16 (MNN CPU): input float32 1x3x192x320 planar RGB 0..1
                for (int i = 0; i < n; i++) {
                    int v = px[i];
                    ff[i] = ((v >> 16) & 0xFF) * (1f / 255f);
                    ff[n + i] = ((v >> 8) & 0xFF) * (1f / 255f);
                    ff[2 * n + i] = (v & 0xFF) * (1f / 255f);
                }
                long tInfer0 = System.nanoTime();
                int rc = MnnDepth.run(mnn, ff, raw);
                statDepthInferNs += System.nanoTime() - tInfer0;
                if (rc != 0) { Log.e(TAG, "MNN depth run rc=" + rc); return; }
            } else {
                ByteBuffer in = pair.in; in.rewind();
                for (int i = 0, j = 0; i < n; i++) {
                    int v = px[i];
                    ff[j++] = ((v >> 16) & 0xFF) * (1f / 255f);
                    ff[j++] = ((v >> 8) & 0xFF) * (1f / 255f);
                    ff[j++] = (v & 0xFF) * (1f / 255f);
                }
                pair.inF.clear(); pair.inF.put(ff); in.rewind();
                ByteBuffer out = pair.out; out.rewind();
                long tInfer0 = System.nanoTime();
                depthInterp.run(in, out);
                statDepthInferNs += System.nanoTime() - tInfer0;
                pair.outF.clear(); pair.outF.get(raw); out.rewind();
            }
            long tp3 = System.nanoTime();

            // Moonlight XR temporal filter: per-texel average, tau = 30 ms (real time)
            long nowNs = System.nanoTime();
            if (depthTau == null || depthTau.length != n) { depthTau = new float[n]; depthTauValid = false; }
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
                long tn = System.nanoTime();
                Log.i(TAG, String.format("timing [%s] pre=%.1f infer=%.1f tau=%.1f band=%.1f norm=%.1f total=%.1f ms",
                        depthModelDesc(), (tp1 - tp0) / 1e6, (tp3 - tp1) / 1e6,
                        (tp4 - tp3) / 1e6, (tp5 - tp4) / 1e6,
                        (tn - tp5) / 1e6, (tn - tp0) / 1e6));
                Log.i(TAG, "depth " + DEPTH_W + "x" + DEPTH_H + " lo=" + rangeLo + " hi=" + rangeHi);
            }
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
        private int program, uEye, uTex, uDepth, uAmount, tex, depthTex, prevTex, uPrevTex, uAlpha, uCrop, uCas, uSgsr, uA4k, uEasu, uSrcTexel, uShowDepth;
        private float cropW = 1f;
        private int uInterpTex, uUseMotion;
        // Moonlight XR occlusion-aware gather warp: per-eye offset map (RG channels) + Newton refine
        private int offsetProgram, offsetTex, offsetFbo;
        private int uOffDepth, uOffDisp, uOffConv;
        private int uOffsetMap, uUseOcclusion, uDispTexels, uLowResWidth, uFrameWidth;
        private boolean offsetOk = false;
        private int lowResW = 0, lowResH = 0;
        private int offsetMapW = 0, offsetMapH = 0;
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
                "uniform vec4 contentCrop;\n" +
                "uniform float casStrength;\n" +
                "uniform float sgsrStrength;\n" +
                "uniform float a4kStrength;\n" +
                "uniform float easuStrength;\n" +
                "uniform vec2 srcTexel;\n" +
                "uniform float eye;\n" +
                "uniform float amount;\n" +
                "uniform float alpha;\n" +
                "uniform float useMotion;\n" +
                "uniform float useOcclusion;\n" +
                "uniform float dispTexels;\n" +
                "uniform float lowResWidth;\n" +
                "uniform float frameWidth;\n" +
                "uniform float showDepth;\n" +
                "in vec2 uv;\n out vec4 color;\n" +
                "vec3 sampleColor(vec2 q){\n" +
                "  vec2 t = clamp(q, vec2(0.0), vec2(1.0));\n" +
                "  if (useMotion > 0.5) return texture(interpTex, t).rgb;\n" +
                "  return mix(texture(prevTex, t).rgb, texture(tex, t).rgb, alpha);\n" +
                "}\n" +
                "// AMD FidelityFX FSR1 EASU: 12-tap edge-adaptive spatial upsampling (MIT)\n" +
                "void easuTap(inout vec3 aC, inout float aW, vec2 off, vec2 dir, vec2 len, float lob, float clp, vec3 c){\n" +
                "  vec2 v;\n" +
                "  v.x = off.x*dir.x + off.y*dir.y;\n" +
                "  v.y = off.x*(-dir.y) + off.y*dir.x;\n" +
                "  v *= len;\n" +
                "  float d2 = min(v.x*v.x + v.y*v.y, clp);\n" +
                "  float wB = 0.4*d2 - 1.0;\n" +
                "  float wA = lob*d2 - 1.0;\n" +
                "  wB *= wB; wA *= wA;\n" +
                "  wB = 1.5625*wB - 0.5625;\n" +
                "  float w = wB*wA;\n" +
                "  aC += c*w; aW += w;\n" +
                "}\n" +
                "void easuSet(inout vec2 dir, inout float len, vec2 pp, float ws, float wt, float wu, float wv, float lA, float lB, float lC, float lD, float lE){\n" +
                "  float w = ws*(1.0-pp.x)*(1.0-pp.y) + wt*pp.x*(1.0-pp.y) + wu*(1.0-pp.x)*pp.y + wv*pp.x*pp.y;\n" +
                "  float lenX = max(abs(lD-lC), abs(lC-lB));\n" +
                "  lenX = lenX > 0.0000001 ? 1.0/lenX : 0.0;\n" +
                "  float dirX = lD - lB;\n" +
                "  dir.x += dirX*w;\n" +
                "  lenX = clamp(abs(dirX)*lenX, 0.0, 1.0);\n" +
                "  len += lenX*lenX*w;\n" +
                "  float lenY = max(abs(lE-lC), abs(lC-lA));\n" +
                "  lenY = lenY > 0.0000001 ? 1.0/lenY : 0.0;\n" +
                "  float dirY = lE - lA;\n" +
                "  dir.y += dirY*w;\n" +
                "  lenY = clamp(abs(dirY)*lenY, 0.0, 1.0);\n" +
                "  len += lenY*lenY*w;\n" +
                "}\n" +
                "\n" +
                "vec3 sampleEasu(vec2 q){\n" +
                "  vec2 tx = srcTexel;\n" +
                "  vec2 pos = q / tx - 0.5;\n" +
                "  vec2 fp = floor(pos);\n" +
                "  vec2 pp = pos - fp;\n" +
                "  vec2 base = (fp + 0.5)*tx;\n" +
                "  vec3 tb = sampleColor(base + vec2(0.0,-1.0)*tx);\n" +
                "  vec3 tc = sampleColor(base + vec2(1.0,-1.0)*tx);\n" +
                "  vec3 te = sampleColor(base + vec2(-1.0, 0.0)*tx);\n" +
                "  vec3 tf = sampleColor(base);\n" +
                "  vec3 tg = sampleColor(base + vec2(1.0, 0.0)*tx);\n" +
                "  vec3 th = sampleColor(base + vec2(2.0, 0.0)*tx);\n" +
                "  vec3 ti = sampleColor(base + vec2(-1.0, 1.0)*tx);\n" +
                "  vec3 tj = sampleColor(base + vec2(0.0, 1.0)*tx);\n" +
                "  vec3 tk = sampleColor(base + vec2(1.0, 1.0)*tx);\n" +
                "  vec3 tl = sampleColor(base + vec2(2.0, 1.0)*tx);\n" +
                "  vec3 tn = sampleColor(base + vec2(0.0, 2.0)*tx);\n" +
                "  vec3 to = sampleColor(base + vec2(1.0, 2.0)*tx);\n" +
                "  float lb = 0.5*tb.b + 0.5*tb.r + tb.g;\n" +
                "  float lc = 0.5*tc.b + 0.5*tc.r + tc.g;\n" +
                "  float le = 0.5*te.b + 0.5*te.r + te.g;\n" +
                "  float lf = 0.5*tf.b + 0.5*tf.r + tf.g;\n" +
                "  float lg = 0.5*tg.b + 0.5*tg.r + tg.g;\n" +
                "  float lh = 0.5*th.b + 0.5*th.r + th.g;\n" +
                "  float li = 0.5*ti.b + 0.5*ti.r + ti.g;\n" +
                "  float lj = 0.5*tj.b + 0.5*tj.r + tj.g;\n" +
                "  float lk = 0.5*tk.b + 0.5*tk.r + tk.g;\n" +
                "  float ll = 0.5*tl.b + 0.5*tl.r + tl.g;\n" +
                "  float ln = 0.5*tn.b + 0.5*tn.r + tn.g;\n" +
                "  float lo = 0.5*to.b + 0.5*to.r + to.g;\n" +
                "  vec2 dir = vec2(0.0);\n" +
                "  float len = 0.0;\n" +
                "  easuSet(dir, len, pp, 1.0, 0.0, 0.0, 0.0, lb, le, lf, lg, lj);\n" +
                "  easuSet(dir, len, pp, 0.0, 1.0, 0.0, 0.0, lc, lf, lg, lh, lk);\n" +
                "  easuSet(dir, len, pp, 0.0, 0.0, 1.0, 0.0, lf, li, lj, lk, ln);\n" +
                "  easuSet(dir, len, pp, 0.0, 0.0, 0.0, 1.0, lg, lj, lk, ll, lo);\n" +
                "  float dirR = dir.x*dir.x + dir.y*dir.y;\n" +
                "  if (dirR < 0.00003051758) { dir = vec2(1.0, 0.0); }\n" +
                "  else { dir *= inversesqrt(dirR); }\n" +
                "  len = len*0.5; len *= len;\n" +
                "  float stretch = (dir.x*dir.x + dir.y*dir.y) / max(abs(dir.x), abs(dir.y));\n" +
                "  vec2 len2 = vec2(1.0 + (stretch - 1.0)*len, 1.0 - 0.5*len);\n" +
                "  float lob = 0.5 + (0.21 - 0.5)*len;\n" +
                "  float clp = 1.0/lob;\n" +
                "  vec3 mn4 = min(min(tf, tg), min(tj, tk));\n" +
                "  vec3 mx4 = max(max(tf, tg), max(tj, tk));\n" +
                "  vec3 aC = vec3(0.0);\n" +
                "  float aW = 0.0;\n" +
                "  easuTap(aC, aW, vec2( 0.0,-1.0)-pp, dir, len2, lob, clp, tb);\n" +
                "  easuTap(aC, aW, vec2( 1.0,-1.0)-pp, dir, len2, lob, clp, tc);\n" +
                "  easuTap(aC, aW, vec2(-1.0, 1.0)-pp, dir, len2, lob, clp, ti);\n" +
                "  easuTap(aC, aW, vec2( 0.0, 1.0)-pp, dir, len2, lob, clp, tj);\n" +
                "  easuTap(aC, aW, vec2( 0.0, 0.0)-pp, dir, len2, lob, clp, tf);\n" +
                "  easuTap(aC, aW, vec2(-1.0, 0.0)-pp, dir, len2, lob, clp, te);\n" +
                "  easuTap(aC, aW, vec2( 1.0, 1.0)-pp, dir, len2, lob, clp, tk);\n" +
                "  easuTap(aC, aW, vec2( 2.0, 1.0)-pp, dir, len2, lob, clp, tl);\n" +
                "  easuTap(aC, aW, vec2( 2.0, 0.0)-pp, dir, len2, lob, clp, th);\n" +
                "  easuTap(aC, aW, vec2( 1.0, 0.0)-pp, dir, len2, lob, clp, tg);\n" +
                "  easuTap(aC, aW, vec2( 1.0, 2.0)-pp, dir, len2, lob, clp, to);\n" +
                "  easuTap(aC, aW, vec2( 0.0, 2.0)-pp, dir, len2, lob, clp, tn);\n" +
                "  return clamp(aC/aW, mn4, mx4);\n" +
                "}\n" +
                "void main(){\n" +
                "  // local = 0..1 across the visible content (capture frame is top-bottom flipped)\n" +
                "  vec2 local = vec2(uv.x, 1.0 - uv.y);\n" +
                "  float cw = contentCrop.z;\n" +
                "  float ch = contentCrop.w;\n" +
                "  float bx = contentCrop.x + local.x * cw;\n" +
                "  float by = contentCrop.y + local.y * ch;\n" +
                "  // grayscale depth view: show the normalised depth map instead of the final composite\n" +
                "  if (showDepth > 0.5) { color = vec4(vec3(texture(depthMap, vec2(bx, by)).r), 1.0); return; }\n" +
                "  float k = eye * 0.012 * amount * cw;\n" +
                // Moonlight XR edge fade: u_edgeFade = edgeFadePx / frameWidth = 8 / 1600
                "  float edge = smoothstep(0.0, 0.005, min(local.x, 1.0 - local.x));\n" +
                "  float inset = 0.0003125;\n" +
                "  float x;\n" +
                "  if (useOcclusion > 0.5) {\n" +
                "    // Moonlight XR gather warp: offset map picked the surface (nearest wins),\n" +
                "    // 2 Newton steps against the depth fix the exact position on it.\n" +
                "    float disp = -k * edge;\n" +
                "    float h = 1.0 / frameWidth;\n" +
                "    int reach = int(ceil(abs(dispTexels) * 0.5)) + 2;\n" +
                "    vec2 enc = texture(offsetMap, vec2(bx, by)).rg;\n" +
                "    float off = (eye < 0.0 ? enc.r : enc.g) - 0.5;\n" +
                "    x = bx + edge * off * 2.0 * float(reach) / lowResWidth;\n" +
                "    for (int i = 0; i < 2; i++) {\n" +
                "      float d0 = texture(depthMap, vec2(x, by)).r;\n" +
                "      float dm = texture(depthMap, vec2(x - h, by)).r;\n" +
                "      float dp = texture(depthMap, vec2(x + h, by)).r;\n" +
                "      float e = (x - bx) + disp * (d0 - 0.5);\n" +
                "      float slope = 1.0 + disp * (dp - dm) / (2.0 * h);\n" +
                "      if (abs(slope) < 0.25) slope = 0.25;\n" +
                "      x -= clamp(e / slope, -4.0 * h, 4.0 * h);\n" +
                "    }\n" +
                "  } else {\n" +
                "    // fallback: shift sample x by eye * k * edge * (depth - 0.5), 2 iterations\n" +
                "    x = bx;\n" +
                "    for (int i = 0; i < 2; i++) {\n" +
                "      float d = texture(depthMap, vec2(clamp(x, contentCrop.x + inset, contentCrop.x + cw - inset), by)).r;\n" +
                "      x = bx + k * edge * (d - 0.5);\n" +
                "    }\n" +
                "  }\n" +
                "  vec2 p = vec2(clamp(x, contentCrop.x + inset, contentCrop.x + cw - inset), by);\n" +
                "  vec3 c = sampleColor(p);\n" +
                "  if (easuStrength > 0.001) {\n" +
                "    c = mix(c, sampleEasu(p), easuStrength);\n" +
                "  }\n" +
                "  float srTotal = casStrength + sgsrStrength + a4kStrength;\n" +
                "  if (srTotal > 0.001) {\n" +
                "    vec2 tx = srcTexel;\n" +
                "    vec3 N = sampleColor(p + vec2(0.0, tx.y));\n" +
                "    vec3 S = sampleColor(p - vec2(0.0, tx.y));\n" +
                "    vec3 E = sampleColor(p + vec2(tx.x, 0.0));\n" +
                "    vec3 W = sampleColor(p - vec2(tx.x, 0.0));\n" +
                "    if (casStrength > 0.001) {\n" +
                "      // AMD FidelityFX CAS 5-tap contrast-adaptive sharpen\n" +
                "      vec3 mn = min(c, min(min(N, S), min(E, W)));\n" +
                "      vec3 mx = max(c, max(max(N, S), max(E, W)));\n" +
                "      vec3 amp = inversesqrt(clamp(min(mn, 2.0 - mx) / max(mx, vec3(0.0001)), 0.0001, 1.0));\n" +
                "      vec3 w = -(1.0 / (amp * 8.0));\n" +
                "      vec3 rcpW = 1.0 / (4.0 * w + 1.0);\n" +
                "      vec3 sharp = clamp(((N + S) + (E + W)) * w * rcpW + c * rcpW, 0.0, 1.0);\n" +
                "      c = mix(c, sharp, casStrength);\n" +
                "    }\n" +
                "    if (sgsrStrength > 0.001) {\n" +
                "      // SGSR1 RCAS-style 9-tap robust contrast-adaptive sharpen\n" +
                "      vec3 NW = sampleColor(p + vec2(-tx.x, tx.y));\n" +
                "      vec3 NE = sampleColor(p + vec2(tx.x, tx.y));\n" +
                "      vec3 SW = sampleColor(p + vec2(-tx.x, -tx.y));\n" +
                "      vec3 SE = sampleColor(p + vec2(tx.x, -tx.y));\n" +
                "      vec3 mn = min(min(NW, NE), min(SW, SE));\n" +
                "      vec3 mx = max(max(NW, NE), max(SW, SE));\n" +
                "      mn = min(mn, min(min(N, S), min(E, W)));\n" +
                "      mx = max(mx, max(max(N, S), max(E, W)));\n" +
                "      vec3 amp = inversesqrt(clamp(min(mn, 2.0 - mx) / max(mx, vec3(0.0001)), 0.0001, 1.0));\n" +
                "      vec3 w = -(1.0 / (amp * (12.0 - 6.0 * sgsrStrength)));\n" +
                "      vec3 rcpW = 1.0 / (6.0 * w + 1.0);\n" +
                "      vec3 ring = ((N + S) + (E + W)) + 0.5 * ((NW + NE) + (SW + SE));\n" +
                "      vec3 sharp = clamp(ring * w * rcpW + c * rcpW, 0.0, 1.0);\n" +
                "      c = mix(c, sharp, sgsrStrength);\n" +
                "    }\n" +
                "    if (a4kStrength > 0.001) {\n" +
                "      // Anime4K-style Clamp Highlights + edge-directed line enhancement\n" +
                "      vec3 hi = max(max(N, S), max(E, W));\n" +
                "      vec3 clamped = min(c, hi);\n" +
                "      vec3 gx = abs(E - W);\n" +
                "      vec3 gy = abs(N - S);\n" +
                "      vec3 edge = max(gx, gy);\n" +
                "      vec3 lap = (N + S + E + W) * 0.25 - c;\n" +
                "      vec3 line = clamped - lap * (1.5 + 2.0 * edge) * a4kStrength;\n" +
                "      c = mix(c, clamp(line, 0.0, 1.0), min(a4kStrength, 1.0));\n" +
                "    }\n" +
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
            uShowDepth = GLES30.glGetUniformLocation(program, "showDepth");
            uCrop = GLES30.glGetUniformLocation(program, "contentCrop");
            uCas = GLES30.glGetUniformLocation(program, "casStrength");
            uSgsr = GLES30.glGetUniformLocation(program, "sgsrStrength");
            uA4k = GLES30.glGetUniformLocation(program, "a4kStrength");
            uEasu = GLES30.glGetUniformLocation(program, "easuStrength");
            uSrcTexel = GLES30.glGetUniformLocation(program, "srcTexel");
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
            // Crop the fixed 1600x900 capture frame to the real content aspect: Horizon's compositor
            // letterboxes the captured window into our VirtualDisplay surface. contentAspect comes from
            // MediaProjection.onCapturedContentResize; if unknown, assume it matches our own window.
            int half = surfaceW / 2;
            float surfaceAspect = surfaceH > 0 ? (float) half / (float) surfaceH : (float) CAP_W / CAP_H;
            float capAspect = (float) CAP_W / (float) CAP_H;
            float ca = contentAspect;
            // Only trust the resize callback when it reports a real source aspect (not the 1600x900
            // VirtualDisplay surface itself); otherwise fill our own window aspect.
            if (!(ca > 0.1f && ca < 10f) || Math.abs(ca - capAspect) < 0.005f) ca = surfaceAspect;
            float cropX = 0f, cropY = 0f, cropUw = 1f, cropVh = 1f;
            if (ca > capAspect) { cropVh = capAspect / ca; cropY = (1f - cropVh) * 0.5f; }
            else { cropUw = ca / capAspect; cropX = (1f - cropUw) * 0.5f; }
            cropW = cropUw;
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
                if (motionOk && swMotion) {
                    try {
                        GlFrame curGl = new GlFrame(tex, 0, CAP_W, CAP_H);
                        if (!motionRefReady) {
                            motion.prepareReference(curGl);
                            motionRefReady = true;
                        } else if (frameNearlyStatic && pairReady) {
                            // static fast pass: identical frame, keep the existing reference/pair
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
            if (motionOk && swMotion && pairReady && !frameNearlyStatic && prevBitmap != null && curFrameNs > prevFrameNs) {
                try {
                    float span = (curFrameNs - prevFrameNs) / 1e6f;
                    float phase = (System.nanoTime() - curFrameNs) / 1e6f / Math.max(1f, span);
                    if (phase < 0f) phase = 0f; else if (phase > 1f) phase = 1f;
                    motion.compose(new GlFrame(prevTex, 0, CAP_W, CAP_H),
                            new GlFrame(tex, 0, CAP_W, CAP_H),
                            new GlFrame(motionOutTex, motionOutFbo, CAP_W, CAP_H),
                            phase, 0.333f);
                    useMotion = true;
                    statMotionUsed++;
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
            GLES30.glUniform1f(uAmount, parallaxAmount);
            boolean useOcclusion = swOcclusion && offsetOk && lowResW > 0;
            GLES30.glActiveTexture(GLES30.GL_TEXTURE4);
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, offsetTex);
            GLES30.glUniform1i(uOffsetMap, 4);
            GLES30.glUniform1f(uUseOcclusion, useOcclusion ? 1f : 0f);
            GLES30.glUniform1f(uDispTexels, 0.012f * parallaxAmount * lowResW * cropW);
            GLES30.glUniform1f(uLowResWidth, lowResW);
            GLES30.glUniform1f(uFrameWidth, CAP_W);
            GLES30.glUniform1f(uShowDepth, swDepthView ? 1f : 0f);
            GLES30.glUniform4f(uCrop, cropX, cropY, cropUw, cropVh);
            GLES30.glUniform1f(uCas, srStrength[0]);
            GLES30.glUniform1f(uSgsr, srStrength[1]);
            GLES30.glUniform1f(uA4k, srStrength[2]);
            GLES30.glUniform1f(uEasu, srStrength[3]);
            GLES30.glUniform2f(uSrcTexel, 1.0f / CAP_W, 1.0f / CAP_H);
            // fit the real content aspect inside each eye's quad (no bars when window aspect matches)
            float aspect = ca;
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
            if (webShare) captureEyeForWeb(ox, oy, cw, ch);
            if (frames >= 120 && !dumped) { dumped = true; dumpSbs(surfaceW, surfaceH); }
            statDrawNs += System.nanoTime() - tDraw0;
            statDraws++;
        }

        // ---- LAN web share: read back the left-eye viewport, scale to 640 wide, JPEG -> server ----
        private long lastWebFrameMs = 0;
        private ByteBuffer webReadBuf;
        private Bitmap webRawBmp, webOutBmp;
        private final android.graphics.Matrix webMatrix = new android.graphics.Matrix();
        private final android.graphics.Paint webPaint =
                new android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG);
        private int webErrCnt = 0;

        private void captureEyeForWeb(int ox, int oy, int cw, int ch) {
            try {
                long now = System.currentTimeMillis();
                if (now - lastWebFrameMs < 120) return; // ~8 fps for the web stream
                lastWebFrameMs = now;
                LanWebServer srv = webServer;
                if (srv == null || !srv.isRunning() || cw < 2 || ch < 2) return;
                int bytes = cw * ch * 4;
                if (webReadBuf == null || webReadBuf.capacity() < bytes)
                    webReadBuf = ByteBuffer.allocateDirect(bytes);
                webReadBuf.position(0);
                webReadBuf.limit(bytes);
                GLES30.glReadPixels(ox, oy, cw, ch, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, webReadBuf);
                if (webRawBmp == null || webRawBmp.getWidth() != cw || webRawBmp.getHeight() != ch)
                    webRawBmp = Bitmap.createBitmap(cw, ch, Bitmap.Config.ARGB_8888);
                webReadBuf.position(0);
                webRawBmp.copyPixelsFromBuffer(webReadBuf);
                int outW = 640, outH = Math.max(2, Math.round(640f * ch / cw));
                if (webOutBmp == null || webOutBmp.getWidth() != outW || webOutBmp.getHeight() != outH)
                    webOutBmp = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888);
                android.graphics.Canvas c = new android.graphics.Canvas(webOutBmp);
                // glReadPixels rows are bottom-up: flip vertically while scaling down
                webMatrix.setScale(outW / (float) cw, -outH / (float) ch);
                webMatrix.postTranslate(0, outH);
                c.drawBitmap(webRawBmp, webMatrix, webPaint);
                java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream(32768);
                webOutBmp.compress(Bitmap.CompressFormat.JPEG, 72, bos);
                srv.publish(bos.toByteArray());
            } catch (Throwable t) {
                if ((webErrCnt++ % 100) == 0) Log.e(TAG, "web capture failed", t);
            }
        }

        /** Rebuild the per-eye offset map from the current depth texture (Moonlight XR offsets pass). */
        private void renderOffsetMap() {
            try {
                if (lowResW == 0) {
                    // one offset texel per depth texel (we already have the model's 512x288 depth)
                    if (offsetTex != 0 && (offsetMapW != DEPTH_W || offsetMapH != DEPTH_H)) {
                        try { GLES30.glDeleteFramebuffers(1, new int[]{offsetFbo}, 0); } catch (Throwable ignored) {}
                        try { GLES30.glDeleteTextures(1, new int[]{offsetTex}, 0); } catch (Throwable ignored) {}
                        offsetTex = 0; offsetFbo = 0;
                    }
                    if (offsetTex == 0) {
                        int[] t = new int[1];
                        GLES30.glGenTextures(1, t, 0); offsetTex = t[0];
                        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, offsetTex);
                        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8,
                                DEPTH_W, DEPTH_H, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null);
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
                        offsetMapW = DEPTH_W; offsetMapH = DEPTH_H;
                        Log.i(TAG, "offset map allocated " + DEPTH_W + "x" + DEPTH_H + " fbo=" + ost);
                    }
                    lowResW = offsetMapW; lowResH = offsetMapH;
                    if (!offsetOk || lowResW <= 0) return;
                }
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, offsetFbo);
                GLES30.glViewport(0, 0, lowResW, lowResH);
                GLES30.glDisable(GLES30.GL_BLEND);
                GLES30.glUseProgram(offsetProgram);
                GLES30.glActiveTexture(GLES30.GL_TEXTURE0);
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, depthTex);
                GLES30.glUniform1i(uOffDepth, 0);
                // dispTexels = separation_signed_px; conv = 0.5 (our convergence is fixed at 0.5)
                GLES30.glUniform1f(uOffDisp, 0.012f * parallaxAmount * lowResW * cropW);
                GLES30.glUniform1f(uOffConv, 0.5f);
                GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
                GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0);
                GLES30.glViewport(0, 0, surfaceW, surfaceH);
            } catch (Throwable t) { Log.e(TAG, "offset map", t); offsetOk = false; }
        }

        private boolean dumped = false;
        boolean isOcclusionOn() { return offsetOk && lowResW > 0; }
        boolean isMotionOn() { return motionOk && swMotion; }
        void resetDepthState() { lowResW = 0; lowResH = 0; lastDepthAt = 0; }

        /** Called (on the GL thread) when a capture ends or a new one starts. */
        void resetState() {
            lastBitmap = null;
            prevBitmap = null;
            lastDepthAt = 0;
            pairReady = false;
            motionRefReady = false;
            lastWebFrameMs = 0;
            prevFrameNs = 0;
            curFrameNs = 0;
            lowResW = 0;
            lowResH = 0;
            if (!inited) return;
            try {
                ByteBuffer black = ByteBuffer.allocateDirect(4);
                black.put((byte) 0).put((byte) 0).put((byte) 0).put((byte) 0);
                black.rewind();
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex);
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA, 1, 1, 0,
                        GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, black);
                black.rewind();
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, prevTex);
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA, 1, 1, 0,
                        GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, black);
                black.rewind();
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, depthTex);
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_LUMINANCE, 1, 1, 0,
                        GLES30.GL_LUMINANCE, GLES30.GL_UNSIGNED_BYTE, black);
            } catch (Throwable t) { Log.e(TAG, "reset textures", t); }
        }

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
        uiHandler.removeCallbacksAndMessages(null);
        captureActive = false;
        capturePending = false;
        try { stopCaptureResources(); } catch (Throwable ignored) {}
        try { if (warmInterp != null) warmInterp.close(); } catch (Throwable ignored) {}
        try { if (warmDelegate != null) warmDelegate.close(); } catch (Throwable ignored) {}
        if (warmMnnHandle != 0) { MnnDepth.destroy(warmMnnHandle); warmMnnHandle = 0; }
        if (mnnHandle != 0) { MnnDepth.destroy(mnnHandle); mnnHandle = 0; }
        try { if (webServer != null) { webServer.stop(); webServer = null; } } catch (Throwable ignored) {}
        try { if (renderer != null) renderer.releaseMotion(); } catch (Throwable ignored) {}
        super.onDestroy();
    }
}
