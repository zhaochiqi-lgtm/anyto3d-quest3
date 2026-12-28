package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.ComponentName;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Rect;
import android.hardware.display.DisplayManager;
import android.hardware.display.VirtualDisplay;
import android.media.Image;
import android.media.ImageReader;
import android.media.MediaCodec;
import android.media.MediaCodecInfo;
import android.media.MediaFormat;
import android.media.MediaMuxer;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.Looper;
import android.os.ParcelFileDescriptor;
import android.provider.MediaStore;
import android.util.Log;
import android.view.Surface;

import java.nio.ByteBuffer;

/**
 * 3-slot "wheel" mirror recorder.
 * Continuously records the mirrored window into a rotating set of 3 MediaStore clips and
 * re-opens the Quest gallery (媒体库) on the newest clip every clip-length second, so the
 * gallery's 2D->3D player appears to play one continuous stream:
 *   - clip k   : currently being recorded (next)
 *   - clip k-1 : currently playing
 *   - clip k-2 : deleted right after the switch
 */
public class WheelRecordActivity extends Activity {
    private static final String TAG = "WheelRecord";
    private static final int REQ = 3002;
    private static final int W = 1280, H = 720;
    private static final long CLIP_MS = 5000;
    private static final int SLOTS = 3;
    private static final int MAX_CLIPS = 40;

    private MediaProjection projection;
    private VirtualDisplay vd;
    private ImageReader reader;
    private volatile Bitmap lastBitmap;
    private volatile Surface curSurface;
    private volatile boolean stopAll = false;
    private Thread drawThread;
    private int imgCount, drawCount;

    private final Uri[] slotUri = new Uri[SLOTS];

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        Log.i(TAG, "onCreate");
        MediaProjectionManager mpm = (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
        startActivityForResult(mpm.createScreenCaptureIntent(
                android.media.projection.MediaProjectionConfig.createConfigForUserChoice()), REQ);
    }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        Log.i(TAG, "onActivityResult req=" + req + " res=" + res + " data=" + (data != null));
        if (req != REQ) return;
        if (res != RESULT_OK || data == null) { Log.w(TAG, "denied"); finish(); return; }
        final int code = res; final Intent d = data;
        startForegroundService(new Intent(this, CaptureFgService.class));
        new Handler(Looper.getMainLooper()).postDelayed(() ->
            new Thread(() -> { try { run(code, d); } catch (Throwable t) { Log.e(TAG, "run", t); } }).start(), 1000);
    }

    private void run(int code, Intent data) throws Exception {
        MediaProjectionManager mpm = (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
        projection = mpm.getMediaProjection(code, data);
        projection.registerCallback(new MediaProjection.Callback() {
            @Override public void onStop() { Log.i(TAG, "projection stopped"); }
        }, new Handler(Looper.getMainLooper()));

        HandlerThread imageThread = new HandlerThread("wrImage");
        imageThread.start();
        Handler imageHandler = new Handler(imageThread.getLooper());
        reader = ImageReader.newInstance(W, H, android.graphics.PixelFormat.RGBA_8888, 3);
        reader.setOnImageAvailableListener(r -> {
            Image img = null;
            try {
                img = r.acquireLatestImage();
                if (img == null) return;
                imgCount++;
                Image.Plane p = img.getPlanes()[0];
                int rowStride = p.getRowStride(), pixelStride = p.getPixelStride();
                Bitmap bmp = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888);
                ByteBuffer cb = p.getBuffer(); cb.rewind();
                if (rowStride == W * 4 && pixelStride == 4) bmp.copyPixelsFromBuffer(cb);
                else {
                    int[] row = new int[W];
                    for (int y = 0; y < H; y++) {
                        cb.position(y * rowStride);
                        cb.asIntBuffer().get(row, 0, W);
                        bmp.setPixels(row, 0, W, 0, y, W, 1);
                    }
                }
                lastBitmap = bmp;
            } catch (Throwable t) { Log.e(TAG, "img", t); }
            finally { if (img != null) img.close(); }
        }, imageHandler);

        vd = projection.createVirtualDisplay("wheelrec", W, H, 240,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR
                        | DisplayManager.VIRTUAL_DISPLAY_FLAG_PRESENTATION,
                reader.getSurface(), null, null);
        Log.i(TAG, "vd=" + (vd != null));

        drawThread = new Thread(this::drawLoop);
        drawThread.start();

        for (int k = 0; k < MAX_CLIPS && !stopAll; k++) {
            int slot = k % SLOTS;
            // free the slot if it still holds an old clip
            if (slotUri[slot] != null) { deleteClip(slotUri[slot]); slotUri[slot] = null; }

            Clip c = startClip();
            Thread.sleep(CLIP_MS);
            finishClip(c);

            slotUri[slot] = c.uri;
            Log.i(TAG, "clip#" + k + " ready " + c.uri + " dur~" + CLIP_MS);

            // open it in the gallery (for k=0 this launches the gallery fresh,
            // for k>0 it is a new VIEW intent to the same singleInstance activity)
            startGallery(c.uri, k);

            // after switching to clip k, the clip from k-2 is no longer needed
            if (k >= 2) {
                int old = (k - 2) % SLOTS;
                if (slotUri[old] != null) { deleteClip(slotUri[old]); slotUri[old] = null; }
            }
        }
        Log.i(TAG, "wheel done");
    }

    private class Clip {
        Uri uri; MediaCodec codec; MediaMuxer muxer; Surface surface;
        int track = -1; boolean muxerStarted; Thread drain; volatile boolean stop;
    }

    private Clip startClip() throws Exception {
        ContentResolver cr = getContentResolver();
        ContentValues v = new ContentValues();
        v.put(MediaStore.Video.Media.DISPLAY_NAME, "wheel_" + System.currentTimeMillis() + ".mp4");
        v.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4");
        v.put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/StereoWindow");
        v.put(MediaStore.Video.Media.IS_PENDING, 1);
        Clip c = new Clip();
        c.uri = cr.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, v);
        ParcelFileDescriptor fd = cr.openFileDescriptor(c.uri, "w");
        c.muxer = new MediaMuxer(fd.getFileDescriptor(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);

        MediaFormat fmt = MediaFormat.createVideoFormat("video/avc", W, H);
        fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        fmt.setInteger(MediaFormat.KEY_BIT_RATE, 8_000_000);
        fmt.setInteger(MediaFormat.KEY_FRAME_RATE, 30);
        fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        c.codec = MediaCodec.createEncoderByType("video/avc");
        c.codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        c.surface = c.codec.createInputSurface();
        c.codec.start();
        curSurface = c.surface;

        c.drain = new Thread(() -> drainClip(c, fd));
        c.drain.start();
        return c;
    }

    private void finishClip(Clip c) throws Exception {
        c.stop = true;
        try { c.codec.signalEndOfInputStream(); } catch (Throwable ignored) {}
        c.drain.join(5000);
        curSurface = null;
        try { c.codec.stop(); } catch (Throwable ignored) {}
        try { c.codec.release(); } catch (Throwable ignored) {}
        try { if (c.muxerStarted) c.muxer.stop(); } catch (Throwable ignored) {}
        try { c.muxer.release(); } catch (Throwable ignored) {}
        ContentValues done = new ContentValues();
        done.put(MediaStore.Video.Media.IS_PENDING, 0);
        getContentResolver().update(c.uri, done, null, null);
    }

    private void drainClip(Clip c, ParcelFileDescriptor fd) {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        int n = 0;
        try {
            while (true) {
                int out = c.codec.dequeueOutputBuffer(info, 10_000);
                if (out == MediaCodec.INFO_TRY_AGAIN_LATER) { if (c.stop) break; continue; }
                if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    c.track = c.muxer.addTrack(c.codec.getOutputFormat());
                    c.muxer.start(); c.muxerStarted = true;
                    continue;
                }
                if (out >= 0) {
                    n++;
                    ByteBuffer buf = c.codec.getOutputBuffer(out);
                    if (buf != null && info.size > 0 && c.muxerStarted) {
                        buf.position(info.offset); buf.limit(info.offset + info.size);
                        c.muxer.writeSampleData(c.track, buf, info);
                    }
                    c.codec.releaseOutputBuffer(out, false);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) break;
                }
            }
        } catch (Throwable t) { Log.e(TAG, "drain", t); }
        try { fd.close(); } catch (Throwable ignored) {}
        Log.i(TAG, "clip drain exit n=" + n);
    }

    private void drawLoop() {
        Rect dst = new Rect(0, 0, W, H);
        long next = System.nanoTime();
        while (!stopAll) {
            Surface s = curSurface; Bitmap b = lastBitmap;
            if (s != null && b != null) {
                try {
                    Canvas c = s.lockHardwareCanvas();
                    c.drawBitmap(b, null, dst, null);
                    s.unlockCanvasAndPost(c);
                    drawCount++;
                } catch (Throwable t) { }
            }
            next += 33_000_000L;
            long sleep = (next - System.nanoTime()) / 1_000_000L;
            if (sleep > 0) try { Thread.sleep(sleep); } catch (InterruptedException ignored) {}
        }
    }

    private void startGallery(Uri uri, int k) {
        Intent i = new Intent(Intent.ACTION_VIEW);
        i.setDataAndType(uri, "video/mp4");
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        if (k > 0) i.addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP);
        i.setComponent(new ComponentName("com.oculus.hzosgallery",
                "com.oculus.hzosgallery.HzOSGalleryActivity"));
        Log.i(TAG, "startGallery k=" + k + " " + uri);
        try { startActivity(i); } catch (Throwable t) { Log.e(TAG, "startGallery", t); }
    }

    private void deleteClip(Uri uri) {
        try {
            int n = getContentResolver().delete(uri, null, null);
            Log.i(TAG, "deleted " + uri + " n=" + n);
        } catch (Throwable t) { Log.e(TAG, "delete", t); }
    }
}
