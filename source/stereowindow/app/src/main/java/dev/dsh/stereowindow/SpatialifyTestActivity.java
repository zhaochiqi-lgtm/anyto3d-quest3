package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.os.Bundle;
import android.os.IBinder;
import android.os.Message;
import android.os.Messenger;
import android.util.Log;
import android.widget.TextView;

/** Probe: can a 3rd-party app bind Horizon Media Player's exported SpatialifyService
 *  (the system 2D-video→3D spatializer) and what does its binder expose? */
public class SpatialifyTestActivity extends Activity {
    private static final String TAG = "SpatialifyTest";
    private TextView tv;
    private StringBuilder sb = new StringBuilder();

    private final ServiceConnection conn = new ServiceConnection() {
        @Override public void onServiceConnected(ComponentName name, IBinder binder) {
            sb.append("connected ").append(name).append('\n');
            try {
                sb.append("desc=").append(binder.getInterfaceDescriptor()).append('\n');
                Log.i(TAG, "desc=" + binder.getInterfaceDescriptor());
                Messenger m = new Messenger(binder);
                sb.append("messenger=").append(m).append('\n');
                // Send a probe message (what=1) with empty bundle; log if service answers.
                Message msg = Message.obtain(null, 1);
                msg.replyTo = null;
                m.send(msg);
                sb.append("sent what=1\n");
            } catch (Throwable t) {
                sb.append("ERR ").append(t).append('\n');
                Log.e(TAG, "bind probe", t);
            }
            tv.setText(sb.toString());
        }
        @Override public void onServiceDisconnected(ComponentName name) { Log.i(TAG, "disconnected"); }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        tv = new TextView(this);
        tv.setTextSize(16f);
        setContentView(tv);
        Intent i = new Intent();
        i.setClassName("com.oculus.horizonmediaplayer",
                "com.oculus.spatialify.service.SpatialifyService");
        i.setPackage("com.oculus.horizonmediaplayer");
        boolean ok = bindService(i, conn, Context.BIND_AUTO_CREATE);
        sb.append("bindService->").append(ok).append('\n');
        Log.i(TAG, "bindService->" + ok);
        tv.setText(sb.toString());
    }
}
