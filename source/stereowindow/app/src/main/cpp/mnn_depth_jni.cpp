// JNI bridge to the MNN runtime for the ZipDepth 320x192 fp16 CPU fallback model
// (zipdepth_320x192_fp16.mnn, taken from Thru3D-Media-Player's release APK assets/depth-mnn/depth_cpu.mnn).
// Input : src float32 1x3x192x320 RGB 0..1 (NCHW)
// Output: depth float32 1x1x192x320 relative inverse depth (larger = nearer)
#include <jni.h>
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>
#include <MNN/MNNForwardType.h>
#include <android/log.h>
#include <cstring>
#include <string>
#include <vector>

#define LOG_TAG "MnnDepthJni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct DepthHandle {
    MNN::Interpreter* interp = nullptr;
    MNN::Session* session = nullptr;
    MNN::Tensor* input = nullptr;
    MNN::Tensor* output = nullptr;
    int inElems = 0;
    int outElems = 0;
};

inline DepthHandle* asHandle(jlong h) { return reinterpret_cast<DepthHandle*>(h); }

} // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_dev_dsh_stereowindow_MnnDepth_nativeCreate(JNIEnv* env, jclass, jstring path, jint threads) {
    const char* p = env->GetStringUTFChars(path, nullptr);
    if (!p) return 0;
    DepthHandle* h = new DepthHandle();
    MNN::Interpreter* interp = MNN::Interpreter::createFromFile(p);
    if (interp == nullptr) {
        LOGE("createFromFile failed: %s", p);
        env->ReleaseStringUTFChars(path, p);
        delete h;
        return 0;
    }
    env->ReleaseStringUTFChars(path, p);
    MNN::ScheduleConfig cfg;
    cfg.type = MNN_FORWARD_CPU;
    cfg.numThread = threads > 0 ? threads : 2;
    MNN::BackendConfig bc;
    bc.precision = MNN::BackendConfig::Precision_Normal;
    bc.power = MNN::BackendConfig::Power_High;
    cfg.backendConfig = &bc;
    MNN::Session* session = interp->createSession(cfg);
    if (session == nullptr) {
        LOGE("createSession failed");
        MNN::Interpreter::destroy(interp);
        delete h;
        return 0;
    }
    h->interp = interp;
    h->session = session;
    h->input = interp->getSessionInput(session, nullptr);
    h->output = interp->getSessionOutput(session, nullptr);
    if (h->input == nullptr || h->output == nullptr) {
        LOGE("getSessionInput/Output failed");
        MNN::Interpreter::destroy(interp);
        delete h;
        return 0;
    }
    h->inElems = h->input->elementSize();
    h->outElems = h->output->elementSize();
    auto ishape = h->input->shape();
    auto oshape = h->output->shape();
    std::string is, os;
    for (int d : ishape) { is += std::to_string(d); is += "x"; }
    for (int d : oshape) { os += std::to_string(d); os += "x"; }
    LOGI("MNN depth session ready threads=%d in=%s(%d) out=%s(%d) dimType=%d",
         (int) threads, is.c_str(), h->inElems, os.c_str(), h->outElems, (int) h->input->getDimensionType());
    return reinterpret_cast<jlong>(h);
}

extern "C" JNIEXPORT void JNICALL
Java_dev_dsh_stereowindow_MnnDepth_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    DepthHandle* h = asHandle(handle);
    if (!h) return;
    if (h->interp) MNN::Interpreter::destroy(h->interp);
    delete h;
}

extern "C" JNIEXPORT jint JNICALL
Java_dev_dsh_stereowindow_MnnDepth_nativeRun(JNIEnv* env, jclass, jlong handle,
                                             jfloatArray inArr, jfloatArray outArr) {
    DepthHandle* h = asHandle(handle);
    if (!h || !h->input || !h->output || !h->interp) return -1;
    jsize inLen = env->GetArrayLength(inArr);
    jsize outLen = env->GetArrayLength(outArr);
    if (inLen < h->inElems || outLen < h->outElems) {
        LOGE("size mismatch in=%d/%d out=%d/%d", (int) inLen, h->inElems, (int) outLen, h->outElems);
        return -2;
    }
    jfloat* inPtr = env->GetFloatArrayElements(inArr, nullptr);
    if (!inPtr) return -3;
    MNN::Tensor hostIn(h->input, h->input->getDimensionType());
    std::memcpy(hostIn.host<float>(), inPtr, (size_t) h->inElems * sizeof(float));
    env->ReleaseFloatArrayElements(inArr, inPtr, JNI_ABORT);
    if (!h->input->copyFromHostTensor(&hostIn)) {
        if (h->input->host<float>() != nullptr) {
            std::memcpy(h->input->host<float>(), hostIn.host<float>(), (size_t) h->inElems * sizeof(float));
        } else {
            LOGE("copyFromHostTensor failed");
            return -4;
        }
    }
    MNN::ErrorCode code = h->interp->runSession(h->session);
    if (code != MNN::NO_ERROR) {
        LOGE("runSession failed code=%d", (int) code);
        return -5;
    }
    MNN::Tensor hostOut(h->output, h->output->getDimensionType());
    if (!h->output->copyToHostTensor(&hostOut)) {
        if (h->output->host<float>() != nullptr) {
            std::memcpy(hostOut.host<float>(), h->output->host<float>(), (size_t) h->outElems * sizeof(float));
        } else {
            LOGE("copyToHostTensor failed");
            return -6;
        }
    }
    jfloat* outPtr = env->GetFloatArrayElements(outArr, nullptr);
    if (!outPtr) return -7;
    std::memcpy(outPtr, hostOut.host<float>(), (size_t) h->outElems * sizeof(float));
    env->ReleaseFloatArrayElements(outArr, outPtr, 0);
    return 0;
}
