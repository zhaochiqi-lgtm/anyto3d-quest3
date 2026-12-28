package dev.dsh.stereowindow;

import android.app.Activity;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.os.Bundle;
import android.util.Log;
import android.widget.TextView;

import org.tensorflow.lite.DataType;
import org.tensorflow.lite.Interpreter;
import org.tensorflow.lite.Tensor;

import java.io.FileInputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.MappedByteBuffer;
import java.nio.channels.FileChannel;
import java.util.Arrays;

/** Probe the moonlight XR zipdepth TFLite models: shapes, types, and a test run. */
public class DepthModelProbeActivity extends Activity {
    private static final String TAG = "DepthModelProbe";

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        TextView tv = new TextView(this); tv.setTextSize(12f); setContentView(tv);
        StringBuilder sb = new StringBuilder();
        for (String asset : new String[]{"zipdepth_512x288_fp16.tflite", "zipdepth_256_int8dr.tflite"}) {
            try {
                MappedByteBuffer mb = load(asset);
                Interpreter it = new Interpreter(mb, new Interpreter.Options().setNumThreads(2));
                Tensor in = it.getInputTensor(0), out = it.getOutputTensor(0);
                String s = asset + ": in " + Arrays.toString(in.shape()) + " " + in.dataType()
                        + " out " + Arrays.toString(out.shape()) + " " + out.dataType();
                Log.i(TAG, s); sb.append(s).append('\n');
                // run a test
                ByteBuffer inBuf = ByteBuffer.allocateDirect(in.numBytes()).order(ByteOrder.nativeOrder());
                int[] is = in.shape(); int ih = is[1], iw = is[2];
                float v = 0.5f;
                if (in.dataType() == DataType.FLOAT32) {
                    while (inBuf.remaining() >= 4) inBuf.putFloat(v);
                } else {
                    while (inBuf.remaining() >= 1) inBuf.put((byte) 0);
                }
                inBuf.rewind();
                ByteBuffer outBuf = ByteBuffer.allocateDirect(out.numBytes()).order(ByteOrder.nativeOrder());
                long t0 = System.currentTimeMillis();
                it.run(inBuf, outBuf);
                long dt = System.currentTimeMillis() - t0;
                float mn = Float.MAX_VALUE, mx = -Float.MAX_VALUE;
                int os = out.numElements();
                if (out.dataType() == DataType.FLOAT32) {
                    outBuf.rewind(); for (int i = 0; i < os; i++) { float f = outBuf.getFloat(); mn = Math.min(mn, f); mx = Math.max(mx, f); }
                }
                String r = "run " + dt + "ms  min=" + mn + " max=" + mx + " elems=" + os;
                Log.i(TAG, r); sb.append(r).append('\n');
                it.close();
            } catch (Throwable t) {
                Log.e(TAG, "fail " + asset, t); sb.append("FAIL " + asset + " " + t).append('\n');
            }
        }
        tv.setText(sb.toString());
    }

    private MappedByteBuffer load(String asset) throws Exception {
        android.content.res.AssetFileDescriptor afd = getAssets().openFd(asset);
        FileInputStream fis = new FileInputStream(afd.getFileDescriptor());
        FileChannel ch = fis.getChannel();
        return ch.map(FileChannel.MapMode.READ_ONLY, afd.getStartOffset(), afd.getDeclaredLength());
    }
}
