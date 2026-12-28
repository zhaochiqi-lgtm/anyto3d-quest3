package dev.dsh.stereowindow;

import android.app.Activity;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.os.Bundle;
import android.os.IBinder;
import android.os.IInterface;
import android.os.Parcel;
import android.util.Log;
import android.widget.TextView;

import java.lang.reflect.Method;

/**
 * Try to bind the Horizon OS depth estimation backing service directly
 * (exported, no permission) and see whether we can drive it via its AIDL binder.
 */
public class DepthBindTestActivity extends Activity {
    private static final String TAG = "DepthBindTest";
    private TextView tv;
    private StringBuilder log = new StringBuilder();

    private final ServiceConnection conn = new ServiceConnection() {
        @Override public void onServiceConnected(ComponentName name, IBinder binder) {
            log.append("connected: ").append(name).append(" binder=").append(binder).append('\n');
            Log.i(TAG, "connected " + name + " binder=" + binder);
            try {
                // descriptor is the first string from the binder's interface descriptor.
                IInterface iface = null;
                try {
                    Class<?> stub = Class.forName("internal.horizonos.perception.depth.IDepthEstimationService$Stub");
                    Method asInterface = stub.getMethod("asInterface", IBinder.class);
                    iface = (IInterface) asInterface.invoke(null, binder);
                    log.append("asInterface=").append(iface).append('\n');
                } catch (Throwable t) {
                    log.append("asInterface ERR: ").append(t).append('\n');
                    Log.e(TAG, "asInterface err", t);
                }
                if (iface != null) {
                    for (Method m : iface.getClass().getMethods()) {
                        if (m.getDeclaringClass() == Object.class) continue;
                        Log.i(TAG, "iface method " + m);
                    }
                    Method isReady = iface.getClass().getMethod("isModelReady");
                    Object r = isReady.invoke(iface);
                    log.append("isModelReady=").append(r).append('\n');
                    Log.i(TAG, "isModelReady=" + r);
                    Method cs = iface.getClass().getMethod("createSession");
                    Object sid = cs.invoke(iface);
                    log.append("createSession=").append(sid).append('\n');
                    Log.i(TAG, "createSession=" + sid);
                }
            } catch (Throwable t) {
                log.append("ERR ").append(t).append('\n');
                Log.e(TAG, "binder call failed", t);
            }
            tv.setText(log.toString());
        }
        @Override public void onServiceDisconnected(ComponentName name) {
            Log.i(TAG, "disconnected " + name);
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        tv = new TextView(this);
        tv.setTextSize(16f);
        setContentView(tv);
        Intent i = new Intent("horizonos.app.depth.DepthEstimationPluginService");
        i.setPackage("com.oculus.systemintelligence");
        boolean ok = bindService(i, conn, Context.BIND_AUTO_CREATE);
        log.append("bindService->").append(ok).append('\n');
        Log.i(TAG, "bindService->" + ok);
        tv.setText(log.toString());
    }
}
