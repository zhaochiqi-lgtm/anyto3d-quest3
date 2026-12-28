package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.Intent;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioManager;
import android.media.AudioPlaybackCaptureConfiguration;
import android.media.AudioRecord;
import android.media.MediaPlayer;
import android.media.projection.MediaProjection;
import android.media.projection.MediaProjectionManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.util.Log;

/**
 * Probe: can we capture the system's playback audio via AudioPlaybackCapture on Quest,
 * and what happens to the captured level when the media volume is 0 (muted)?
 */
public class AudioProbeActivity extends Activity {
    private static final String TAG = "AudioProbe";
    private static final int REQ = 3003;

    private AudioRecord rec;
    private volatile boolean stop = false;
    private Thread t;
    private MediaPlayer mp;

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        MediaProjectionManager mpm = (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
        startActivityForResult(mpm.createScreenCaptureIntent(
                android.media.projection.MediaProjectionConfig.createConfigForUserChoice()), REQ);
    }

    @Override protected void onActivityResult(int req, int res, Intent data) {
        super.onActivityResult(req, res, data);
        Log.i(TAG, "onActivityResult req=" + req + " res=" + res + " data=" + (data != null));
        if (req != REQ || res != RESULT_OK || data == null) { finish(); return; }
        final int code = res; final Intent d = data;
        new Handler(Looper.getMainLooper()).postDelayed(() -> startProbe(code, d), 500);
    }

    private void startProbe(int code, Intent data) {
        try {
            MediaProjectionManager mpm = (MediaProjectionManager) getSystemService(MEDIA_PROJECTION_SERVICE);
            MediaProjection projection = mpm.getMediaProjection(code, data);
            projection.registerCallback(new MediaProjection.Callback() {
                @Override public void onStop() { Log.i(TAG, "projection stopped"); }
            }, new Handler(Looper.getMainLooper()));

            // play a tone from our own app (own uid capture needs addMatchingUid)
            try {
                mp = new MediaPlayer();
                mp.setDataSource("/data/local/tmp/tone.wav");
                mp.setAudioAttributes(new AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC).build());
                mp.setLooping(true);
                mp.prepare();
                mp.start();
                Log.i(TAG, "tone playing=" + mp.isPlaying());
            } catch (Throwable e) { Log.e(TAG, "mp fail", e); }

            AudioPlaybackCaptureConfiguration cfg = new AudioPlaybackCaptureConfiguration.Builder(projection)
                    .addMatchingUsage(AudioAttributes.USAGE_MEDIA)
                    .addMatchingUsage(AudioAttributes.USAGE_GAME)
                    .addMatchingUsage(AudioAttributes.USAGE_UNKNOWN)
                    .addMatchingUid(android.os.Process.myUid())
                    .build();
            AudioFormat af = new AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(48000)
                    .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                    .build();
            rec = new AudioRecord.Builder()
                    .setAudioFormat(af)
                    .setBufferSizeInBytes(48000 * 2 * 2)
                    .setAudioPlaybackCaptureConfig(cfg)
                    .build();
            Log.i(TAG, "AudioRecord state=" + rec.getState() + " recording=" + rec.getRecordingState());
            rec.startRecording();

            final AudioManager am = (AudioManager) getSystemService(AUDIO_SERVICE);
            Log.i(TAG, "vol music before=" + am.getStreamVolume(AudioManager.STREAM_MUSIC));
            t = new Thread(() -> {
                short[] buf = new short[4800];
                long t0 = System.currentTimeMillis();
                int phase = 0;
                while (!stop) {
                    int n = rec.read(buf, 0, buf.length);
                    double sum = 0; int cnt = 0;
                    for (int i = 0; i < n; i++) { sum += (double) buf[i] * buf[i]; cnt++; }
                    double rms = cnt > 0 ? Math.sqrt(sum / cnt) : 0;
                    long el = System.currentTimeMillis() - t0;
                    if (el / 1000 != phase) {
                        phase = (int) (el / 1000);
                        Log.i(TAG, "sec=" + phase + " rms=" + (int) rms + " vol=" + am.getStreamVolume(AudioManager.STREAM_MUSIC));
                        if (phase == 3) {
                            am.setStreamVolume(AudioManager.STREAM_MUSIC, 0, 0);
                            Log.i(TAG, "SET volume 0 -> now " + am.getStreamVolume(AudioManager.STREAM_MUSIC));
                        }
                        if (phase == 6) {
                            am.setStreamVolume(AudioManager.STREAM_MUSIC, 9, 0);
                            Log.i(TAG, "SET volume 9 -> now " + am.getStreamVolume(AudioManager.STREAM_MUSIC));
                        }
                        if (phase >= 9) break;
                    }
                }
                Log.i(TAG, "probe loop exit");
            });
            t.start();
        } catch (Throwable e) { Log.e(TAG, "startProbe fail", e); }
    }

    @Override protected void onDestroy() {
        stop = true;
        try { if (rec != null) { rec.stop(); rec.release(); } } catch (Throwable ignored) {}
        try { if (mp != null) mp.release(); } catch (Throwable ignored) {}
        super.onDestroy();
    }
}
