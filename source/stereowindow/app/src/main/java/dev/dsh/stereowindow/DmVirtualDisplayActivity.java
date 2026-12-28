package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.Context;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;
import android.view.Gravity;
import android.widget.FrameLayout;
import android.widget.TextView;

import java.nio.ByteBuffer;

/**
 * Round 4: create a virtual display with DisplayManager (NOT MediaProjection).
 * No projection consent, no system flag override: our uid owns the display.
 * Then adb shell `am start --display <id>` can put another app on it.
 */
public class DmVirtualDisplayActivity extends Activity {
    private static final String TAG = "StereoDmVd";
    private static final int HTTP_PORT = 8790;
    private static volatile byte[] latestPng = null;
    private static final int W = 1280, H = 720;

    private TextView status;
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

        reader = ImageReader.newInstance(W, H, android.graphics.PixelFormat.RGBA_8888, 3);
        final long[] lastLog = {0};
        final int[] count = {0};
        reader.setOnImageAvailableListener(r -> {
            Image img = null;
            try {
                img = r.acquireLatestImage();
                if (img == null) return;
                count[0]++;
                long now = System.currentTimeMillis();
                if (now - lastLog[0] > 2000) {
                    lastLog[0] = now;
                    Log.i(TAG, "frames=" + count[0]);
                    saveFrame(img);
                }
            } catch (Throwable t) { Log.e(TAG, "img", t); }
            finally { if (img != null) img.close(); }
        }, new Handler(Looper.getMainLooper()));

        DisplayManager dm = (DisplayManager) getSystemService(Context.DISPLAY_SERVICE);
        try {
            // PUBLIC so the display is visible to the system; no AUTO_MIRROR so it is its own content.
            vd = dm.createVirtualDisplay("dshvd", W, H, 240, reader.getSurface(),
                    DisplayManager.VIRTUAL_DISPLAY_FLAG_PUBLIC);
            int id = vd != null && vd.getDisplay() != null ? vd.getDisplay().getDisplayId() : -1;
            Log.i(TAG, "DisplayManager vd created=" + (vd != null) + " displayId=" + id);
            status.setText("dm displayId=" + id);
        } catch (Throwable t) {
            Log.e(TAG, "createVirtualDisplay failed", t);
            status.setText("dm vd failed: " + t);
        }

        new Thread(() -> {
            try (java.net.ServerSocket ss = new java.net.ServerSocket(HTTP_PORT)) {
                Log.i(TAG, "http " + HTTP_PORT);
                while (true) {
                    java.net.Socket s = ss.accept();
                    try {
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
        }, "dm-http").start();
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
            java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
            bmp.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, bos);
            latestPng = bos.toByteArray();
        } catch (Throwable t) { Log.e(TAG, "saveFrame", t); }
    }

    @Override
    protected void onDestroy() {
        try { if (vd != null) vd.release(); } catch (Throwable ignored) {}
        try { if (reader != null) reader.close(); } catch (Throwable ignored) {}
        super.onDestroy();
    }
}
