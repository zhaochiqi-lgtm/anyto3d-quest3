package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Message;
import android.os.Messenger;
import android.os.SharedMemory;
import android.system.OsConstants;
import android.util.Log;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.nio.ByteBuffer;

/**
 * Drives Horizon Media Player's exported SpatialifyService (the system 2D->3D converter):
 *   bind -> send what=2 {spatializer_buffer=SharedMemory(w*h*12), image_width, image_height,
 *   referrer, conversion_id, dilation, stereo_divergence} -> response content_uri="buffer_processed"
 *   -> SBS bitmap written at buffer offset w*h*4 (w*2 x h RGBA).
 */
public class SpatialifyBufferTestActivity extends Activity {
    private static final String TAG = "SpatialifyBufTest";
    private static final int W = 512, H = 288;

    private TextView tv;
    private ImageView iv;
    private Messenger service;
    private final Messenger reply = new Messenger(new Handler(Looper.getMainLooper()) {
        @Override public void handleMessage(Message msg) {
            Bundle b = msg.getData();
            String cu = b == null ? null : b.getString("content_uri");
            int cid = b == null ? -1 : b.getInt("conversion_id", -1);
            Log.i(TAG, "reply what=" + msg.what + " content_uri=" + cu + " conversion_id=" + cid);
            tv.setText("reply what=" + msg.what + " content_uri=" + cu + " id=" + cid);
            if ("buffer_processed".equals(cu)) {
                readResult();
            }
        }
    });

    private SharedMemory shm;
    private ByteBuffer mapped;

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        LinearLayout ll = new LinearLayout(this);
        ll.setOrientation(LinearLayout.VERTICAL);
        tv = new TextView(this);
        tv.setTextSize(14f);
        iv = new ImageView(this);
        ll.addView(tv); ll.addView(iv);
        setContentView(ll);

        Intent i = new Intent();
        i.setClassName("com.oculus.horizonmediaplayer", "com.oculus.spatialify.service.SpatialifyService");
        i.setPackage("com.oculus.horizonmediaplayer");
        boolean ok = bindService(i, conn, Context.BIND_AUTO_CREATE);
        Log.i(TAG, "bindService->" + ok);
        tv.setText("bindService->" + ok);
    }

    private final ServiceConnection conn = new ServiceConnection() {
        @Override public void onServiceConnected(ComponentName name, IBinder binder) {
            Log.i(TAG, "connected " + name);
            service = new Messenger(binder);
            try {
                sendRequest();
            } catch (Throwable t) {
                Log.e(TAG, "sendRequest failed", t);
                tv.setText("ERR " + t);
            }
        }
        @Override public void onServiceDisconnected(ComponentName name) { Log.i(TAG, "disconnected"); }
    };

    private void sendRequest() throws Exception {
        Bitmap src = makeTestBitmap(W, H);
        shm = SharedMemory.create("spatializerBuffer", W * H * 12);
        mapped = shm.map(OsConstants.PROT_READ | OsConstants.PROT_WRITE, 0, W * H * 12);
        mapped.position(0);
        src.copyPixelsToBuffer(mapped);
        mapped.position(0);

        Bundle b = new Bundle();
        b.putParcelable("spatializer_buffer", shm);
        b.putInt("image_width", W);
        b.putInt("image_height", H);
        b.putString("referrer", getPackageName());
        b.putInt("conversion_id", 42);
        b.putInt("dilation", 8);
        b.putFloat("stereo_divergence", 1.0f);

        Message m = Message.obtain(null, 2);
        m.setData(b);
        m.replyTo = reply;
        service.send(m);
        Log.i(TAG, "sent what=2 w=" + W + " h=" + H);
        tv.setText("sent what=2 ...\n" + tv.getText());
    }

    private void readResult() {
        try {
            mapped.position(W * H * 4);
            int sbsW = W * 2;
            Bitmap sbs = Bitmap.createBitmap(sbsW, H, Bitmap.Config.ARGB_8888);
            sbs.copyPixelsFromBuffer(mapped);
            iv.setImageBitmap(sbs);
            Log.i(TAG, "got SBS bitmap " + sbsW + "x" + H);
            tv.setText(tv.getText() + "\ngot SBS " + sbsW + "x" + H);
        } catch (Throwable t) {
            Log.e(TAG, "readResult failed", t);
        }
    }

    private Bitmap makeTestBitmap(int w, int h) {
        Bitmap b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        Canvas c = new Canvas(b);
        c.drawColor(Color.DKGRAY);
        Paint p = new Paint();
        p.setColor(Color.RED); c.drawRect(0, 0, w / 3f, h / 2f, p);
        p.setColor(Color.GREEN); c.drawRect(w / 3f, 0, 2 * w / 3f, h / 2f, p);
        p.setColor(Color.BLUE); c.drawRect(2 * w / 3f, 0, w, h / 2f, p);
        p.setColor(Color.YELLOW); c.drawRect(0, h / 2f, w / 2f, h, p);
        p.setColor(Color.CYAN); c.drawRect(w / 2f, h / 2f, w, h, p);
        p.setColor(Color.WHITE); p.setTextSize(48); c.drawText("3D TEST", w / 4f, h * 0.7f, p);
        return b;
    }
}
