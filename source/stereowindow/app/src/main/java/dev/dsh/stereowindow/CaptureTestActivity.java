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
 * Round 2 probe: can MediaProjection capture the Quest screen?
 * Requests consent, then reads frames from an ImageReader fed by a VirtualDisplay.
 * Logs resolution + frames per second, so we know whether it really produces pixels.
 */
public class CaptureTestActivity extends Activity {
    private static final String TAG = "StereoCapture";
    private static final int REQ = 1001;
    private static volatile byte[] latestPng = null;
    private static final int HTTP_PORT = 8788;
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
        try {
            startActivityForResult(mpm.createScreenCaptureIntent(), REQ);
            status.setText("requesting screen capture consent...");
        } catch (Throwable t) {
            Log.e(TAG, "createScreenCaptureIntent failed", t);
            status.setText("createScreenCaptureIntent failed: " + t);
        }
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        Log.i(TAG, "onActivityResult code=" + resultCode + " data=" + (data != null));
        if (requestCode != REQ) return;
        if (resultCode != RESULT_OK || data == null) {
            status.setText("consent denied: " + resultCode);
            return;
        }
        final int code = resultCode;
        final Intent intentData = data;
        try {
            // Android 14: a mediaProjection-type foreground service must be running
            // before getMediaProjection() is called. startForegroundService is async,
            // so wait a moment for the service to reach startForeground.
            startForegroundService(new Intent(this, CaptureFgService.class));
            new Handler(Looper.getMainLooper()).postDelayed(() -> {
                try {
                    MediaProjectionManager mpm =
                            (MediaProjectionManager) getSystemService(Context.MEDIA_PROJECTION_SERVICE);
                    projection = mpm.getMediaProjection(code, intentData);
                    if (projection == null) {
                        status.setText("getMediaProjection returned null");
                        return;
                    }
                    startCapture();
                } catch (Throwable t) {
                    Log.e(TAG, "startCapture failed", t);
                    status.setText("startCapture failed: " + t);
                }
            }, 1200);
        } catch (Throwable t) {
            Log.e(TAG, "startCapture failed", t);
            status.setText("startCapture failed: " + t);
        }
    }

    private void startCapture() {
        DisplayManager dm = (DisplayManager) getSystemService(Context.DISPLAY_SERVICE);
        android.util.DisplayMetrics metrics = getResources().getDisplayMetrics();
        int w = metrics.widthPixels, h = metrics.heightPixels;
        Log.i(TAG, "display metrics " + w + "x" + h);

        // Android 14 requires a registered callback before createVirtualDisplay().
        projection.registerCallback(new MediaProjection.Callback() {
            @Override
            public void onStop() {
                Log.i(TAG, "MediaProjection stopped");
            }
        }, new Handler(Looper.getMainLooper()));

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
                    double fps = count[0] * 1000.0 / (now - t0[0]);
                    Log.i(TAG, "frames=" + count[0] + " fps=" + String.format("%.1f", fps));
                    sample[0]++;
                    {
                        // Every ~2s, refresh the stored frame so HTTP always serves a current screen.
                        Image.Plane p = img.getPlanes()[0];
                        ByteBuffer buf = p.getBuffer();
                        int stride = p.getRowStride();
                        long sum = 0; int n = 0;
                        for (int y = 0; y < img.getHeight(); y += 97) {
                            for (int x = 0; x < img.getWidth(); x += 97) {
                                int idx = y * stride + x * 4;
                                if (idx < buf.limit()) {
                                    sum += (buf.get(idx) & 0xFF) + (buf.get(idx + 1) & 0xFF) + (buf.get(idx + 2) & 0xFF);
                                    n++;
                                }
                            }
                        }
                        Log.i(TAG, "pixel sample mean=" + (n > 0 ? sum / (3 * n) : -1) + " n=" + n);
                        final int cnt = count[0];
                        final int iw = img.getWidth(), ih = img.getHeight();
                        runOnUiThread(() -> status.setText(
                                "MediaProjection OK " + iw + "x" + ih
                                        + " frames=" + cnt));
                        try {
                            Image.Plane[] planes = img.getPlanes();
                            Image.Plane plane = planes[0];
                            int rowStride = plane.getRowStride();
                            int pixelStride = plane.getPixelStride();
                            int cw = img.getWidth(), ch = img.getHeight();
                            ByteBuffer cbuf = plane.getBuffer();
                            cbuf.rewind();
                            android.graphics.Bitmap bmp = android.graphics.Bitmap.createBitmap(cw, ch,
                                    android.graphics.Bitmap.Config.ARGB_8888);
                            if (rowStride == cw * 4 && pixelStride == 4) {
                                bmp.copyPixelsFromBuffer(cbuf);
                            } else {
                                // Stride != width*4: copy row by row.
                                int[] row = new int[cw];
                                for (int y = 0; y < ch; y++) {
                                    cbuf.position(y * rowStride);
                                    cbuf.asIntBuffer().get(row, 0, cw);
                                    bmp.setPixels(row, 0, cw, 0, y, cw, 1);
                                }
                            }
                            android.util.Log.i(TAG, "rowStride=" + rowStride + " pixelStride=" + pixelStride
                                    + " wh=" + cw + "x" + ch);
                            java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
                            bmp.compress(android.graphics.Bitmap.CompressFormat.PNG, 100, bos);
                            latestPng = bos.toByteArray();
                            Log.i(TAG, "frame buffer ready: " + latestPng.length + " bytes");
                        } catch (Throwable te) {
                            Log.e(TAG, "save frame", te);
                        }
                    }
                }
            } catch (Throwable t) {
                Log.e(TAG, "image listener", t);
            } finally {
                if (img != null) img.close();
            }
        }, new Handler(Looper.getMainLooper()));

        vd = projection.createVirtualDisplay("stereocap", w, h, getResources().getDisplayMetrics().densityDpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR, reader.getSurface(), null, null);
        Log.i(TAG, "virtual display created: " + (vd != null) + " " + w + "x" + h);
        status.setText("capturing " + w + "x" + h + "...");

        // Tiny HTTP endpoint so adb forward can pull a captured frame:
        //   adb forward tcp:8788 tcp:8788 ; curl http://127.0.0.1:8788/cap.png
        new Thread(() -> {
            try (java.net.ServerSocket ss = new java.net.ServerSocket(HTTP_PORT)) {
                Log.i(TAG, "http server on " + HTTP_PORT);
                while (true) {
                    java.net.Socket s = ss.accept();
                    try {
                        byte[] png = latestPng;
                        java.io.OutputStream o = s.getOutputStream();
                        String head = "HTTP/1.0 200 OK\r\nContent-Type: image/png\r\nContent-Length: "
                                + (png == null ? 0 : png.length) + "\r\n\r\n";
                        o.write(head.getBytes("ASCII"));
                        if (png != null) o.write(png);
                        o.flush();
                    } catch (Throwable ignored) {
                    } finally {
                        try { s.close(); } catch (Throwable ignored) {}
                    }
                }
            } catch (Throwable t) {
                Log.e(TAG, "http server", t);
            }
        }, "cap-http").start();
    }

    @Override
    protected void onDestroy() {
        try { if (vd != null) vd.release(); } catch (Throwable ignored) {}
        try { if (projection != null) projection.stop(); } catch (Throwable ignored) {}
        try { if (reader != null) reader.close(); } catch (Throwable ignored) {}
        super.onDestroy();
    }
}
