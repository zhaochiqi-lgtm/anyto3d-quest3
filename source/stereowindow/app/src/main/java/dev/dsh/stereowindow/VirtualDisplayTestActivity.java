package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.widget.FrameLayout;
import android.widget.TextView;

import java.nio.ByteBuffer;

/**
 * Round 3 probe: does an app launched onto a MediaProjection virtual display
 * actually render there (and can we read its frames)?
 *
 * Flow: consent -> MediaProjection.createVirtualDisplay(PUBLIC|OWN_CONTENT_ONLY)
 *       -> launch a target app with ActivityOptions.setLaunchDisplayId(displayId)
 *       -> ImageReader on the virtual display's surface.
 */
public class VirtualDisplayTestActivity extends Activity {
    private static final String TAG = "StereoVDisplay";
    private static final int REQ = 1002;
    private static volatile byte[] latestPng = null;
    private static final int HTTP_PORT = 8789;
    private static final String TARGET = "com.hghubx.app";
    private static final String TARGET_CLASS = "com.hghubx.app.MainActivity";

    private TextView status;
    private MediaProjection projection;
    private VirtualDisplay vd;
    private ImageReader reader;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        status = new TextView(this);
        status.setTextColor(0xFFFFFFFF);
        status.setTextSize(20);
        status.setGravity(Gravity.CENTER);
        FrameLayout root = new FrameLayout(this);
        root.addView(status, new FrameLayout.LayoutParams(-1, -1));
        setContentView(root);

        MediaProjectionManager mpm =
                (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
        startActivityForResult(mpm.createScreenCaptureIntent(), REQ);
        status.setText("requesting consent...");
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != REQ) return;
        if (resultCode != RESULT_OK || data == null) {
            status.setText("denied " + resultCode);
            return;
        }
        final int code = resultCode;
        final Intent intentData = data;
        startForegroundService(new Intent(this, CaptureFgService.class));
        new Handler(Looper.getMainLooper()).postDelayed(() -> start(code, intentData), 1200);
    }

    private void start(int code, Intent data) {
        MediaProjectionManager mpm =
                (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
        projection = mpm.getMediaProjection(code, data);
        if (projection == null) { status.setText("null projection"); return; }
        projection.registerCallback(new MediaProjection.Callback() {
            @Override public void onStop() { Log.i(TAG, "projection stopped"); }
        }, new Handler(Looper.getMainLooper()));

        int w = 1280, h = 720, dpi = 240;
        reader = ImageReader.newInstance(w, h, android.graphics.PixelFormat.RGBA_8888, 3);
        final int[] count = {0};
        final long[] t0 = {System.currentTimeMillis()};
        final long[] lastLog = {0};
        final int[] sample = {0};

        reader.setOnImageAvailableListener(r -> {
            Image img = null;
            try {
                img = r.acquireLatestImage();
                if (img == null) return;
                count[0]++;
                long now = System.currentTimeMillis();
                if (now - lastLog[0] > 2000) {
                    lastLog[0] = now;
                    Log.i(TAG, "frames=" + count[0] + " fps=" + String.format("%.1f", count[0] * 1000.0 / (now - t0[0])));
                    sample[0]++;
                    saveFrame(img);
                }
            } catch (Throwable t) { Log.e(TAG, "img", t); }
            finally { if (img != null) img.close(); }
        }, new Handler(Looper.getMainLooper()));

        // A private virtual display (no PUBLIC flag) is owned by our uid, and
        // isCallerAllowedToLaunchOnDisplay() allows the owner to launch on it.
        // OWN_CONTENT_ONLY stops the screen mirror.
        // PUBLIC: another app may render on this display.
        // OWN_CONTENT_ONLY: drop the implicit AUTO_MIRROR that PUBLIC adds,
        // so the display shows only the activity launched onto it.
        int flags = DisplayManager.VIRTUAL_DISPLAY_FLAG_PUBLIC
                | DisplayManager.VIRTUAL_DISPLAY_FLAG_OWN_CONTENT_ONLY;
        vd = projection.createVirtualDisplay("stereovd", w, h, dpi, flags,
                reader.getSurface(), null, null);
        int displayId = vd != null && vd.getDisplay() != null ? vd.getDisplay().getDisplayId() : -1;
        Log.i(TAG, "virtual display created=" + (vd != null) + " displayId=" + displayId);
        status.setText("vd displayId=" + displayId);

        if (displayId > 0) {
            try {
                Intent launch = getPackageManager().getLaunchIntentForPackage(TARGET);
                if (launch == null) {
                    // Quest package manager often returns null; build an explicit intent.
                    launch = new Intent(Intent.ACTION_MAIN);
                    launch.addCategory(Intent.CATEGORY_LAUNCHER);
                    launch.setPackage(TARGET);
                    launch.setClassName(TARGET, TARGET_CLASS);
                }
                launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                android.app.ActivityOptions opts = android.app.ActivityOptions.makeBasic();
                opts.setLaunchDisplayId(displayId);
                startActivity(launch, opts.toBundle());
                Log.i(TAG, "launched " + TARGET + " on display " + displayId);
            } catch (Throwable t) {
                Log.e(TAG, "launch on display failed", t);
            }
        }

        new Thread(() -> {
            try (java.net.ServerSocket ss = new java.net.ServerSocket(HTTP_PORT)) {
                Log.i(TAG, "http " + HTTP_PORT);
                while (true) {
                    java.net.Socket s = ss.accept();
                    try {
                        // Read the request first: closing with unread data
                        // would send RST and truncate the response.
                        java.io.InputStream in = s.getInputStream();
                        byte[] tmp = new byte[1024];
                        s.setSoTimeout(2000);
                        try { in.read(tmp); } catch (Throwable ignored) {}
                        byte[] png = latestPng;
                        java.io.OutputStream o = s.getOutputStream();
                        o.write(("HTTP/1.0 200 OK\r\nContent-Type: image/png\r\nContent-Length: "
                                + (png == null ? 0 : png.length) + "\r\nConnection: close\r\n\r\n").getBytes("ASCII"));
                        if (png != null) o.write(png);
                        o.flush();
                        try { s.shutdownOutput(); } catch (Throwable ignored) {}
                    } catch (Throwable ignored) {} finally { try { s.close(); } catch (Throwable ignored) {} }
                }
            } catch (Throwable t) { Log.e(TAG, "http", t); }
        }, "vd-http").start();
    }

    private void saveFrame(Image img) {
        try {
            Image.Plane plane = img.getPlanes()[0];
            int rowStride = plane.getRowStride(), pixelStride = plane.getPixelStride();
            int cw = img.getWidth(), ch = img.getHeight();
            android.graphics.Bitmap bmp = android.graphics.Bitmap.createBitmap(cw, ch,
                    android.graphics.Bitmap.Config.ARGB_8888);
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
            long sum = 0; int n = 0;
            for (int y = 0; y < ch; y += 61) for (int x = 0; x < cw; x += 61) {
                int p = bmp.getPixel(x, y);
                sum += ((p >> 16) & 255) + ((p >> 8) & 255) + (p & 255); n++;
            }
            Log.i(TAG, "rowStride=" + rowStride + " mean=" + (n > 0 ? sum / (3 * n) : -1));
            java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
            bmp.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, bos);
            latestPng = bos.toByteArray();
            Log.i(TAG, "frame ready " + latestPng.length);
        } catch (Throwable t) { Log.e(TAG, "saveFrame", t); }
    }

    @Override
    protected void onDestroy() {
        try { if (vd != null) vd.release(); } catch (Throwable ignored) {}
        try { if (projection != null) projection.stop(); } catch (Throwable ignored) {}
        try { if (reader != null) reader.close(); } catch (Throwable ignored) {}
        super.onDestroy();
    }
}
