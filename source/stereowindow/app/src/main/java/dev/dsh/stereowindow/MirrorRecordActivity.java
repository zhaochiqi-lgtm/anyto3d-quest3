package dev.dsh.stereowindow;

import android.app.Activity;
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
 * Record a live window mirror into a real MP4 in MediaStore, then launch the Quest gallery
 * (媒体库) on it so the gallery's own 2D->3D (SpatialifyService) takes over.
 *
 * v2: MediaProjection -> ImageReader -> redraw last bitmap at 30fps into the encoder's input
 * surface (lockHardwareCanvas), so static windows still produce a continuous 30fps stream.
 */
public class MirrorRecordActivity extends Activity {
    private static final String TAG = "MirrorRecord";
    private static final int REQ = 3001;
    private static final int W = 1280, H = 720;
    private static final long RECORD_MS = 8000;

    private MediaProjection projection;
    private VirtualDisplay vd;
    private ImageReader reader;
    private MediaCodec codec;
    private MediaMuxer muxer;
    private Surface inSurface;
    private HandlerThread imageThread;
    private Handler imageHandler;
    private int track = -1;
    private volatile boolean muxerStarted = false;
    private volatile boolean stop = false;
    private volatile Bitmap lastBitmap;
    private volatile int imgCount = 0, drawCount = 0;
    private Uri outUri;
    private ParcelFileDescriptor outFd;
    private Thread drainThread, drawThread;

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
            new Thread(() -> { try { run(code, d); } catch (Throwable t) { Log.e(TAG, "run", t); finish(); } }).start(), 1000);
    }

    private void run(int code, Intent data) throws Exception {
        MediaProjectionManager mpm = (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
        projection = mpm.getMediaProjection(code, data);
        projection.registerCallback(new MediaProjection.Callback() {
            @Override public void onStop() { Log.i(TAG, "projection stopped"); }
        }, new Handler(Looper.getMainLooper()));

        ContentResolver cr = getContentResolver();
        ContentValues v = new ContentValues();
        String name = "mirror_" + System.currentTimeMillis() + ".mp4";
        v.put(MediaStore.Video.Media.DISPLAY_NAME, name);
        v.put(MediaStore.Video.Media.MIME_TYPE, "video/mp4");
        v.put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/StereoWindow");
        v.put(MediaStore.Video.Media.IS_PENDING, 1);
        outUri = cr.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, v);
        Log.i(TAG, "inserted " + outUri);
        outFd = cr.openFileDescriptor(outUri, "w");
        muxer = new MediaMuxer(outFd.getFileDescriptor(), MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4);

        MediaFormat fmt = MediaFormat.createVideoFormat("video/avc", W, H);
        fmt.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface);
        fmt.setInteger(MediaFormat.KEY_BIT_RATE, 8_000_000);
        fmt.setInteger(MediaFormat.KEY_FRAME_RATE, 30);
        fmt.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1);
        codec = MediaCodec.createEncoderByType("video/avc");
        codec.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE);
        inSurface = codec.createInputSurface();
        codec.start();

        drainThread = new Thread(this::drain);
        drainThread.start();

        // ImageReader <- virtual display (this is what worked in StereoMirrorActivity)
        imageThread = new HandlerThread("mrImage");
        imageThread.start();
        imageHandler = new Handler(imageThread.getLooper());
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
                if (imgCount <= 3 || imgCount % 30 == 0) Log.i(TAG, "img#" + imgCount);
            } catch (Throwable t) { Log.e(TAG, "img", t); }
            finally { if (img != null) img.close(); }
        }, imageHandler);
        vd = projection.createVirtualDisplay("mirrorrec", W, H, 240,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR
                        | DisplayManager.VIRTUAL_DISPLAY_FLAG_PRESENTATION,
                reader.getSurface(), null, null);
        Log.i(TAG, "vd=" + (vd != null));

        // redraw loop: always push the latest bitmap to the encoder surface at ~30fps
        drawThread = new Thread(() -> {
            Rect dst = new Rect(0, 0, W, H);
            long next = System.nanoTime();
            while (!stop) {
                try {
                    Bitmap b = lastBitmap;
                    if (b != null) {
                        Canvas c = inSurface.lockHardwareCanvas();
                        c.drawBitmap(b, null, dst, null);
                        inSurface.unlockCanvasAndPost(c);
                        drawCount++;
                        if (drawCount <= 3 || drawCount % 30 == 0) Log.i(TAG, "draw#" + drawCount);
                    }
                } catch (Throwable t) { Log.e(TAG, "draw", t); break; }
                next += 33_000_000L;
                long sleep = (next - System.nanoTime()) / 1_000_000L;
                if (sleep > 0) try { Thread.sleep(sleep); } catch (InterruptedException ignored) {}
            }
            Log.i(TAG, "draw loop exit, draws=" + drawCount + " imgs=" + imgCount);
        });
        drawThread.start();

        Thread.sleep(RECORD_MS);
        stop = true;
        drawThread.join(2000);
        try { codec.signalEndOfInputStream(); } catch (Throwable ignored) {}
        drainThread.join(5000);
        try { codec.stop(); } catch (Throwable ignored) {}
        try { codec.release(); } catch (Throwable ignored) {}
        try { if (muxerStarted) muxer.stop(); } catch (Throwable ignored) {}
        try { muxer.release(); } catch (Throwable ignored) {}
        try { outFd.close(); } catch (Throwable ignored) {}
        try { if (vd != null) vd.release(); } catch (Throwable ignored) {}
        try { reader.close(); } catch (Throwable ignored) {}
        try { projection.stop(); } catch (Throwable ignored) {}

        ContentValues done = new ContentValues();
        done.put(MediaStore.Video.Media.IS_PENDING, 0);
        cr.update(outUri, done, null, null);
        Log.i(TAG, "ready " + outUri + " imgs=" + imgCount + " draws=" + drawCount);

        Intent i = new Intent(Intent.ACTION_VIEW);
        i.setDataAndType(outUri, "video/mp4");
        i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        i.setComponent(new android.content.ComponentName("com.oculus.hzosgallery",
                "com.oculus.hzosgallery.HzOSGalleryActivity"));
        Log.i(TAG, "launch gallery " + i);
        startActivity(i);
        finish();
    }

    private void drain() {
        MediaCodec.BufferInfo info = new MediaCodec.BufferInfo();
        int n = 0, tryAgain = 0;
        while (true) {
            try {
                int out = codec.dequeueOutputBuffer(info, 10_000);
                if (out == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    tryAgain++;
                    if (stop) break;
                    continue;
                }
                if (out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    track = muxer.addTrack(codec.getOutputFormat());
                    muxer.start();
                    muxerStarted = true;
                    Log.i(TAG, "muxer started track=" + track);
                    continue;
                }
                if (out >= 0) {
                    n++;
                    if (n <= 3 || n % 30 == 0) Log.i(TAG, "enc#" + n + " size=" + info.size + " flags=" + info.flags + " pts=" + info.presentationTimeUs);
                    ByteBuffer buf = codec.getOutputBuffer(out);
                    if (buf != null && info.size > 0 && muxerStarted) {
                        buf.position(info.offset); buf.limit(info.offset + info.size);
                        muxer.writeSampleData(track, buf, info);
                    }
                    codec.releaseOutputBuffer(out, false);
                    if ((info.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) { Log.i(TAG, "EOS at n=" + n); break; }
                } else {
                    Log.i(TAG, "dequeue other " + out);
                }
            } catch (Throwable t) { Log.e(TAG, "drain after n=" + n, t); break; }
        }
        Log.i(TAG, "drain exit n=" + n + " tryAgain=" + tryAgain);
    }
}
