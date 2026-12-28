package dev.dsh.stereowindow;

import android.app.Activity;
import android.opengl.GLES30;
import android.opengl.GLSurfaceView;
import android.os.Bundle;
import android.util.Log;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.TextView;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;

import javax.microedition.khronos.egl.EGLConfig;
import javax.microedition.khronos.opengles.GL10;

/**
 * Minimal probe for Horizon OS "stereo surface composition" (SDK 207+).
 *
 * The whole SurfaceView is a side-by-side (SBS) buffer: left half is the left
 * eye, right half the right eye.  SurfaceViewExt.setStereoComposition tells the
 * Quest compositor to split it per eye, so a plain app window shows stereo.
 */
public class MainActivity extends Activity {
    private static final String TAG = "StereoWindow";
    private StereoView view;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        FrameLayout root = new FrameLayout(this);
        view = new StereoView(this);
        root.addView(view, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        TextView tv = new TextView(this);
        tv.setText("StereoWindow: SBS surface + surface composition (SDK 207)");
        tv.setTextColor(0xFFFFFFFF);
        tv.setGravity(Gravity.CENTER);
        root.addView(tv, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        setContentView(root);
        Log.i(TAG, "apiVersion=" + safeApiVersion());
    }

    private static String safeApiVersion() {
        try {
            return String.valueOf(metavr.os.Build.Version.getApiVersion());
        } catch (Throwable t) {
            return "unavailable: " + t;
        }
    }

    /** GLSurfaceView that draws a side-by-side stereo test pattern. */
    static class StereoView extends GLSurfaceView implements GLSurfaceView.Renderer {
        private int program;
        private int uEye;

        private static final String VERT = """
                #version 300 es
                out vec2 uv;
                void main() {
                    vec2 v = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
                    uv = v;
                    gl_Position = vec4(v * 2.0 - 1.0, 0.0, 1.0);
                }
                """;

        // Left eye: sample pattern shifted one way; right eye the other.
        private static final String FRAG = """
                #version 300 es
                precision highp float;
                uniform float eye;      // -1 left, +1 right
                in vec2 uv;
                out vec4 color;
                void main() {
                    // Checkerboard in a virtual space with a horizontal disparity.
                    vec2 p = vec2(uv.x + eye * 0.030, uv.y);
                    vec2 g = floor(p * vec2(16.0, 9.0));
                    float c = mod(g.x + g.y, 2.0);
                    vec3 col = mix(vec3(0.08, 0.12, 0.20), vec3(0.92, 0.92, 0.92), c);
                    // A red horizontal bar near the centre for parallax reference.
                    if (uv.y > 0.48 && uv.y < 0.52) col = vec3(1.0, 0.2, 0.2);
                    color = vec4(col, 1.0);
                }
                """;

        StereoView(android.content.Context context) {
            super(context);
            setEGLContextClientVersion(3);
            setRenderer(this);
            setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
        }

        @Override
        public void surfaceCreated(android.view.SurfaceHolder holder) {
            try {
                int api = metavr.os.Build.Version.getApiVersion();
                if (api >= 207) {
                    metavr.view.SurfaceViewExt.setStereoComposition(
                            this, metavr.view.SurfaceControlExt.STEREO_COMPOSITION_SIDE_BY_SIDE);
                    Log.i(TAG, "setStereoComposition(SIDE_BY_SIDE) applied, api=" + api);
                } else {
                    Log.w(TAG, "Horizon SDK api=" + api + " < 207: stereo composition unavailable");
                }
            } catch (Throwable t) {
                Log.e(TAG, "setStereoComposition failed", t);
            }
            super.surfaceCreated(holder);
        }

        private static int compile(int type, String src) {
            int s = GLES30.glCreateShader(type);
            GLES30.glShaderSource(s, src);
            GLES30.glCompileShader(s);
            int[] ok = new int[1];
            GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0);
            if (ok[0] == 0) throw new RuntimeException(GLES30.glGetShaderInfoLog(s));
            return s;
        }

        @Override
        public void onSurfaceCreated(GL10 gl, EGLConfig config) {
            int vs = compile(GLES30.GL_VERTEX_SHADER, VERT);
            int fs = compile(GLES30.GL_FRAGMENT_SHADER, FRAG);
            program = GLES30.glCreateProgram();
            GLES30.glAttachShader(program, vs);
            GLES30.glAttachShader(program, fs);
            GLES30.glLinkProgram(program);
            int[] ok = new int[1];
            GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, ok, 0);
            if (ok[0] == 0) throw new RuntimeException(GLES30.glGetProgramInfoLog(program));
            uEye = GLES30.glGetUniformLocation(program, "eye");
        }

        @Override
        public void onSurfaceChanged(GL10 gl, int width, int height) {
            // With stereo composition the EGL drawable is 2x the logical width.
            // The callback may only describe the logical holder, so query the
            // real surface size like e3d-browser does.
            int[] size = new int[1];
            android.opengl.EGLDisplay display = android.opengl.EGL14.eglGetCurrentDisplay();
            android.opengl.EGLSurface surface =
                    android.opengl.EGL14.eglGetCurrentSurface(android.opengl.EGL14.EGL_DRAW);
            int qw = android.opengl.EGL14.eglQuerySurface(
                    display, surface, android.opengl.EGL14.EGL_WIDTH, size, 0) && size[0] > 0
                    ? size[0] : width;
            int qh = android.opengl.EGL14.eglQuerySurface(
                    display, surface, android.opengl.EGL14.EGL_HEIGHT, size, 0) && size[0] > 0
                    ? size[0] : height;
            surfaceW = qw;
            surfaceH = qh;
            Log.i(TAG, "surfaceChanged callback=" + width + "x" + height
                    + " eglSurface=" + qw + "x" + qh);
            GLES30.glViewport(0, 0, qw, qh);
        }

        private int surfaceW, surfaceH;

        @Override
        public void onDrawFrame(GL10 gl) {
            GLES30.glClearColor(0f, 0f, 0f, 1f);
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT);
            GLES30.glUseProgram(program);
            int w = surfaceW, h = surfaceH;
            if (w < 2 || h <= 0) return;
            int half = w / 2;
            // Full SBS buffer: left half eye=-1, right half eye=+1.
            GLES30.glViewport(0, 0, half, h);
            GLES30.glUniform1f(uEye, -1f);
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
            GLES30.glViewport(half, 0, half, h);
            GLES30.glUniform1f(uEye, 1f);
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, 3);
        }
    }
}
