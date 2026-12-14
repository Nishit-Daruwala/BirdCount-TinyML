// Fast int8 CONV_2D and DEPTHWISE_CONV_2D for the ESP32 (Xtensa LX6).
//
// Same arithmetic as TFLite Micro's reference kernels (same padding rule, same per-channel
// rounding), so the outputs are bit-identical. Only the memory access is faster:
//   * the reference code recomputes a 4-D offset for every weight; here pointers just advance
//   * the input patch is copied once per output pixel as int16 with the zero point already
//     removed, then every output channel is one dot product over it
//   * hot loops run from IRAM and are compiled with -O3
// Prepare (shapes, multipliers, arena use) is still the library's own code.
#ifndef BIRDCOUNT_FAST_KERNELS_H_
#define BIRDCOUNT_FAST_KERNELS_H_

#include <Arduino.h>

#include "tensorflow/lite/micro/kernels/conv.h"
#include "tensorflow/lite/micro/kernels/depthwise_conv.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/micro_op_resolver.h"

#pragma GCC push_options
#pragma GCC optimize("O3")

namespace fast {

constexpr int kMaxPatch = 256;      // largest kernel_h * kernel_w * in_channels this file accepts
constexpr int kMaxChannels = 128;   // largest channel count
static int16_t g_patch[kMaxPatch];
static int32_t g_acc[kMaxChannels];

// tflite::MultiplyByQuantizedMultiplier (double rounding version), inlined
static inline __attribute__((always_inline)) int32_t Requant(int32_t x, int32_t mult, int32_t shift) {
  const int left = shift > 0 ? shift : 0, right = shift > 0 ? 0 : -shift;
  const int64_t ab = (int64_t)(x * (1 << left)) * mult;
  const int64_t v = ab + (ab >= 0 ? (1 << 30) : (1 - (1 << 30)));
  const int32_t hi = (int32_t)((v + (v < 0 ? 0x7fffffffLL : 0)) >> 31);     // divide by 2^31, towards zero
  const int32_t mask = (1 << right) - 1;
  const int32_t rem = hi & mask, thr = (mask >> 1) + (hi < 0 ? 1 : 0);
  return (hi >> right) + (rem > thr ? 1 : 0);
}

static inline __attribute__((always_inline)) int8_t Clamp(int32_t v, int32_t lo, int32_t hi) {
  return (int8_t)(v < lo ? lo : (v > hi ? hi : v));
}

static IRAM_ATTR __attribute__((noinline)) int32_t Dot(const int8_t* w, const int16_t* x, int n) {
  int32_t a = 0;
  int i = n >> 3;
  while (i--) {
    a += w[0] * x[0]; a += w[1] * x[1]; a += w[2] * x[2]; a += w[3] * x[3];
    a += w[4] * x[4]; a += w[5] * x[5]; a += w[6] * x[6]; a += w[7] * x[7];
    w += 8; x += 8;
  }
  for (n &= 7; n--;) a += *w++ * *x++;
  return a;
}

static IRAM_ATTR __attribute__((noinline)) void MulAdd(int32_t* acc, const int8_t* w, const int8_t* x, int32_t off, int n) {
  for (; n >= 4; n -= 4, acc += 4, w += 4, x += 4) {
    acc[0] += w[0] * (x[0] + off); acc[1] += w[1] * (x[1] + off);
    acc[2] += w[2] * (x[2] + off); acc[3] += w[3] * (x[3] + off);
  }
  for (; n--; ++acc, ++w, ++x) *acc += *w * (*x + off);
}

static inline const TfLiteEvalTensor* In(TfLiteContext* c, TfLiteNode* n, int i) { return tflite::micro::GetEvalInput(c, n, i); }

static void* Init(TfLiteContext* context, const char*, size_t) {
  return context->AllocatePersistentBuffer(context, sizeof(tflite::OpDataConv));
}

static IRAM_ATTR TfLiteStatus ConvEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor *in = In(context, node, 0), *flt = In(context, node, 1);
  const TfLiteEvalTensor* bias = node->inputs->size == 3 ? In(context, node, 2) : nullptr;
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(context, node, 0);
  const auto& p = *static_cast<const TfLiteConvParams*>(node->builtin_data);
  const auto& d = *static_cast<const tflite::OpDataConv*>(node->user_data);
  const int ih = in->dims->data[1], iw = in->dims->data[2], ic = in->dims->data[3];
  const int oh = out->dims->data[1], ow = out->dims->data[2], oc = out->dims->data[3];
  const int kh = flt->dims->data[1], kw = flt->dims->data[2], n = kh * kw * ic;
  const int32_t off = -d.input_zero_point;
  const int8_t *x = in->data.int8, *w = flt->data.int8;
  const int32_t* b = bias ? bias->data.i32 : nullptr;
  int8_t* y = out->data.int8;
  for (int oy = 0; oy < oh; ++oy) {
    const int y0 = oy * p.stride_height - d.padding.height;
    for (int ox = 0; ox < ow; ++ox) {
      const int x0 = ox * p.stride_width - d.padding.width;
      int16_t* q = g_patch;
      for (int ky = 0; ky < kh; ++ky)
        for (int kx = 0; kx < kw; ++kx) {
          const int yy = y0 + ky, xx = x0 + kx;
          if (yy >= 0 && yy < ih && xx >= 0 && xx < iw) {
            const int8_t* s = x + (yy * iw + xx) * ic;
            for (int c = ic; c--;) *q++ = (int16_t)(*s++ + off);
          } else {
            for (int c = ic; c--;) *q++ = 0;      // outside the image adds nothing
          }
        }
      const int8_t* wc = w;
      for (int c = 0; c < oc; ++c, wc += n) {
        const int32_t a = Dot(wc, g_patch, n) + (b ? b[c] : 0);
        *y++ = Clamp(Requant(a, d.per_channel_output_multiplier[c], d.per_channel_output_shift[c]) + d.output_zero_point,
                     d.output_activation_min, d.output_activation_max);
      }
    }
  }
  return kTfLiteOk;
}

static IRAM_ATTR TfLiteStatus DepthwiseEval(TfLiteContext* context, TfLiteNode* node) {
  const TfLiteEvalTensor *in = In(context, node, 0), *flt = In(context, node, 1);
  const TfLiteEvalTensor* bias = node->inputs->size == 3 ? In(context, node, 2) : nullptr;
  TfLiteEvalTensor* out = tflite::micro::GetEvalOutput(context, node, 0);
  const auto& p = *static_cast<const TfLiteDepthwiseConvParams*>(node->builtin_data);
  const auto& d = *static_cast<const tflite::OpDataConv*>(node->user_data);
  const int ih = in->dims->data[1], iw = in->dims->data[2], ch = in->dims->data[3];
  const int oh = out->dims->data[1], ow = out->dims->data[2];
  const int kh = flt->dims->data[1], kw = flt->dims->data[2];
  const int32_t off = -d.input_zero_point;
  const int8_t *x = in->data.int8, *w = flt->data.int8;
  const int32_t* b = bias ? bias->data.i32 : nullptr;
  int8_t* y = out->data.int8;
  for (int oy = 0; oy < oh; ++oy) {
    const int y0 = oy * p.stride_height - d.padding.height;
    for (int ox = 0; ox < ow; ++ox) {
      const int x0 = ox * p.stride_width - d.padding.width;
      for (int c = 0; c < ch; ++c) g_acc[c] = b ? b[c] : 0;
      for (int ky = 0; ky < kh; ++ky)
        for (int kx = 0; kx < kw; ++kx) {
          const int yy = y0 + ky, xx = x0 + kx;
          if (yy < 0 || yy >= ih || xx < 0 || xx >= iw) continue;
          MulAdd(g_acc, w + (ky * kw + kx) * ch, x + (yy * iw + xx) * ch, off, ch);
        }
      for (int c = 0; c < ch; ++c)
        *y++ = Clamp(Requant(g_acc[c], d.per_channel_output_multiplier[c], d.per_channel_output_shift[c]) + d.output_zero_point,
                     d.output_activation_min, d.output_activation_max);
    }
  }
  return kTfLiteOk;
}

// Use the fast code only for the layer shapes it supports; anything else stops at start-up.
static TfLiteStatus ConvPrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(tflite::ConvPrepare(context, node));
  const TfLiteEvalTensor *in = In(context, node, 0), *f = In(context, node, 1);
  const auto& p = *static_cast<const TfLiteConvParams*>(node->builtin_data);
  TF_LITE_ENSURE(context, in->type == kTfLiteInt8 && in->dims->data[0] == 1);
  TF_LITE_ENSURE(context, f->dims->data[3] == in->dims->data[3]);
  TF_LITE_ENSURE(context, f->dims->data[1] * f->dims->data[2] * f->dims->data[3] <= kMaxPatch);
  TF_LITE_ENSURE(context, p.dilation_width_factor == 1 && p.dilation_height_factor == 1);
  return kTfLiteOk;
}

static TfLiteStatus DepthwisePrepare(TfLiteContext* context, TfLiteNode* node) {
  TF_LITE_ENSURE_STATUS(tflite::DepthwiseConvPrepare(context, node));
  const TfLiteEvalTensor* in = In(context, node, 0);
  const auto& p = *static_cast<const TfLiteDepthwiseConvParams*>(node->builtin_data);
  TF_LITE_ENSURE(context, in->type == kTfLiteInt8 && in->dims->data[0] == 1 && in->dims->data[3] <= kMaxChannels);
  TF_LITE_ENSURE(context, p.depth_multiplier == 1 && p.dilation_width_factor == 1 && p.dilation_height_factor == 1);
  return kTfLiteOk;
}

// The library resolver does not accept custom versions of built-in ops, so wrap it.
class Resolver : public tflite::MicroOpResolver {
 public:
  explicit Resolver(const tflite::MicroOpResolver& base) : base_(base) {
    conv_ = *base.FindOp(tflite::BuiltinOperator_CONV_2D);
    conv_.init = Init; conv_.prepare = ConvPrepare; conv_.invoke = ConvEval;
    dw_ = *base.FindOp(tflite::BuiltinOperator_DEPTHWISE_CONV_2D);
    dw_.init = Init; dw_.prepare = DepthwisePrepare; dw_.invoke = DepthwiseEval;
  }
  const TfLiteRegistration* FindOp(tflite::BuiltinOperator op) const override {
    if (op == tflite::BuiltinOperator_CONV_2D) return &conv_;
    if (op == tflite::BuiltinOperator_DEPTHWISE_CONV_2D) return &dw_;
    return base_.FindOp(op);
  }
  const TfLiteRegistration* FindOp(const char* op) const override { return base_.FindOp(op); }
  BuiltinParseFunction GetOpDataParser(tflite::BuiltinOperator op) const override { return base_.GetOpDataParser(op); }

 private:
  const tflite::MicroOpResolver& base_;
  TfLiteRegistration conv_, dw_;
};

}  // namespace fast

#pragma GCC pop_options

#endif  // BIRDCOUNT_FAST_KERNELS_H_
