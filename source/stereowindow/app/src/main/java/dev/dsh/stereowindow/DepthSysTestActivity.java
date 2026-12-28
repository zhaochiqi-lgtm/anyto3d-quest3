package dev.dsh.stereowindow;

import android.app.Activity;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;

import java.lang.reflect.Method;

/**
 * Probe whether Horizon OS's built-in depth estimation service
 * (system service "depth_estimation" -> horizonos.perception.depth.DepthEstimationManager)
 * is usable from a normal third-party app.
 */
public class DepthSysTestActivity extends Activity {
    private static final String TAG = "DepthSysTest";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        TextView tv = new TextView(this);
        tv.setTextSize(18f);
        setContentView(tv);
        StringBuilder sb = new StringBuilder("depth_estimation probe\n");

        try {
            Object mgr = getSystemService("depth_estimation");
            sb.append("service=").append(mgr == null ? "null" : mgr.getClass().getName()).append('\n');
            Log.i(TAG, "service=" + mgr);
            if (mgr != null) {
                for (Method m : mgr.getClass().getMethods()) {
                    if (m.getDeclaringClass() != Object.class)
                        Log.i(TAG, "method " + m);
                    if (m.getName().equals("isAvailable") && m.getParameterCount() == 0) {
                        Object r = m.invoke(mgr);
                        sb.append("isAvailable=").append(r).append('\n');
                        Log.i(TAG, "isAvailable=" + r);
                    }
                }
            }
        } catch (Throwable t) {
            sb.append("probe1 ERR ").append(t).append('\n');
            Log.e(TAG, "probe1 failed", t);
        }

        // Step 2: try createSession() directly (skip isAvailable which queries user 0).
        try {
            Object mgr = getSystemService("depth_estimation");
            Method cs = mgr.getClass().getMethod("createSession");
            Object session = cs.invoke(mgr);
            sb.append("createSession=").append(session).append('\n');
            Log.i(TAG, "createSession=" + session);
        } catch (Throwable t) {
            sb.append("createSession ERR ").append(t).append('\n');
            Log.e(TAG, "createSession failed", t);
        }
        tv.setText(sb.toString());
    }
}
