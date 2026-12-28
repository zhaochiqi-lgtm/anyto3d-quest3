package dev.dsh.stereowindow;

/**
 * Minimal JNI wrapper around the MNN CPU runtime for the ZipDepth 320x192 fp16 fallback model
 * (zipdepth_320x192_fp16.mnn, same file as Thru3D-Media-Player's depth-mnn/depth_cpu.mnn).
 * Native library libmnn_depth_jni.so is prebuilt against libMNN.so (MNN 3.6.2 release).
 */
final class MnnDepth {
    static {
        System.loadLibrary("mnn_depth_jni");
    }

    private MnnDepth() {}

    /** Returns a handle > 0 on success, 0 on failure. */
    static native long nativeCreate(String modelPath, int threads);

    static native void nativeDestroy(long handle);

    /** Runs one inference. input: float[3*h*w] planar RGB 0..1; output: float[h*w]. Returns 0 on success. */
    static native int nativeRun(long handle, float[] input, float[] output);

    static long create(String modelPath, int threads) {
        try {
            return nativeCreate(modelPath, threads);
        } catch (Throwable t) {
            return 0L;
        }
    }

    static void destroy(long handle) {
        if (handle == 0L) return;
        try {
            nativeDestroy(handle);
        } catch (Throwable ignored) {}
    }

    static int run(long handle, float[] input, float[] output) {
        if (handle == 0L) return -1;
        try {
            return nativeRun(handle, input, output);
        } catch (Throwable t) {
            return -100;
        }
    }
}
