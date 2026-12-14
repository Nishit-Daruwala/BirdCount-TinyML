// BirdCount on a plain ESP32 (DevKit V1 / WROOM-32), laptop microphone over USB.
//
// The laptop (src/esp32_link.py) streams 16 kHz int16 audio over the USB serial port.
// Everything TinyML runs HERE on the ESP32: TFLite Micro audio frontend -> int8 49x40
// features -> int8 model -> counting rules. Results go back as text lines.
//
// Laptop -> ESP32, binary packets:  'B' 'C' <type> <len lo> <len hi> <payload> <sum8(payload)>
//   'P'  ping                 -> I line
//   'R'  reset stream state   -> K
//   'S'  skipped <uint32 samples> (live mode, board was busy): restart the window -> K
//   'A'  audio chunk (int16 LE, normally 512 samples)  -> [W line] [E line] K
//   'C'  one 1 s clip (16000 int16 LE)  -> C line (features hash, scores, timings)
//   'F'  one feature matrix (1960 int8) -> F line (scores, timing): model only
// ESP32 -> laptop, text lines:
//   I ready model=<B> arena=<B> used=<B> heap=<B> cpu=<MHz> ...
//   C <fnv1a32 of features> <9 int8 scores> <frontend us> <model us>
//   F <9 int8 scores> <model us>
//   W <window end ms> <top class> <9 int8 scores> <frontend us> <model us>
//   E <time ms> <class> <score>        (a counted bird call)
//   K                                  (packet done: send the next one)
//   X <message>                        (error)
//
// Build: python -m src.esp32_link build   (or Arduino IDE, board "ESP32 Dev Module")

#include <Arduino.h>
#include <TensorFlowLite_ESP32.h>
#include <new>
#include "driver/uart.h"

#include "tensorflow/lite/experimental/microfrontend/lib/frontend.h"
#include "tensorflow/lite/experimental/microfrontend/lib/frontend_util.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "model_settings.h"
#include "fast_kernels.h"   // same results as the library kernels, much faster

namespace {

constexpr uint32_t kBaud = 921600;
constexpr int kMaxPayload = kWindowSamples * 2;   // a full 1 s clip

tflite::MicroErrorReporter g_error_reporter;
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_input = nullptr;
TfLiteTensor* g_output = nullptr;
uint8_t* g_arena = nullptr;
int g_arena_size = 0;
constexpr int kMaxArena = 160 * 1024;
FrontendState g_frontend;

uint8_t* g_packet = nullptr;     // incoming payload
int16_t* g_ring = nullptr;       // last 1 s of streamed audio (oldest first)
int8_t g_features[kFeatureSize];
int8_t g_scores[kNumClasses];

// stream + counting state (mirrors src/stream_sim.py run_device / count_events)
uint32_t g_new = 0, g_filled = 0;
uint64_t g_total = 0;            // samples received since reset
float g_hist[kSmoothWindows][kNumClasses];
int g_hist_n = 0, g_hist_pos = 0;
float g_last[kNumClasses];
int g_active = -1;

// ------------------------------------------------------------------ setup helpers
bool SetupFrontend() {
  FrontendConfig c;
  c.window.size_ms = kFeatureWindowMs;
  c.window.step_size_ms = kFeatureStrideMs;
  c.filterbank.num_channels = kFeatureBins;
  c.filterbank.lower_band_limit = kLowerBandLimit;
  c.filterbank.upper_band_limit = kUpperBandLimit;
  c.noise_reduction.smoothing_bits = kSmoothingBits;
  c.noise_reduction.even_smoothing = kEvenSmoothing;
  c.noise_reduction.odd_smoothing = kOddSmoothing;
  c.noise_reduction.min_signal_remaining = kMinSignalRemaining;
  c.pcan_gain_control.enable_pcan = kEnablePcan ? 1 : 0;
  c.pcan_gain_control.strength = kPcanStrength;
  c.pcan_gain_control.offset = kPcanOffset;
  c.pcan_gain_control.gain_bits = kGainBits;
  c.log_scale.enable_log = kEnableLog ? 1 : 0;
  c.log_scale.scale_shift = kScaleShift;
  return FrontendPopulateState(&c, &g_frontend, kSampleRate) == 1;
}

void ResetStream() {
  memset(g_ring, 0, kWindowSamples * sizeof(int16_t));
  g_new = g_filled = 0;
  g_total = 0;
  g_hist_n = g_hist_pos = 0;
  for (int i = 0; i < kNumClasses; ++i) g_last[i] = -1e9f;
  g_active = -1;
}

// ------------------------------------------------------------------ TinyML
// 1 s of int16 audio -> int8 [49 x 40]. Fresh frontend state per window, exactly like
// the TensorFlow op used in training (stateless anyway: noise reduction + PCAN off).
int ComputeFeatures(const int16_t* audio) {
  FrontendReset(&g_frontend);
  const int16_t* p = audio;
  size_t left = kWindowSamples;
  int frames = 0;
  while (left > 0 && frames < kFeatureFrames) {
    size_t read = 0;
    FrontendOutput out = FrontendProcessSamples(&g_frontend, p, left, &read);
    p += read;
    left -= read;
    if (out.values != nullptr && out.size == (size_t)kFeatureBins) {
      for (int b = 0; b < kFeatureBins; ++b)
        g_features[frames * kFeatureBins + b] = FrontendToInt8(out.values[b]);
      ++frames;
    }
    if (read == 0) break;
  }
  return frames;
}

bool RunModel(const int8_t* features) {
  memcpy(g_input->data.int8, features, kFeatureSize);   // input scale 1/128, zp 0: q IS the input
  if (g_interpreter->Invoke() != kTfLiteOk) return false;
  memcpy(g_scores, g_output->data.int8, kNumClasses);
  return true;
}

float Prob(int8_t q) { return (q - kOutputZeroPoint) * kOutputScale; }

uint32_t Fnv1a(const int8_t* d, int n) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < n; ++i) { h ^= (uint8_t)d[i]; h *= 16777619u; }
  return h;
}

void PrintScores() {
  for (int i = 0; i < kNumClasses; ++i) { Serial.print(' '); Serial.print((int)g_scores[i]); }
}

// ------------------------------------------------------------------ packet handlers
void HandleClip(const int16_t* audio) {
  uint32_t t0 = micros();
  int frames = ComputeFeatures(audio);
  uint32_t t1 = micros();
  if (frames != kFeatureFrames) { Serial.printf("X frames=%d\n", frames); return; }
  if (!RunModel(g_features)) { Serial.println("X invoke failed"); return; }
  uint32_t t2 = micros();
  Serial.printf("C %08lx", (unsigned long)Fnv1a(g_features, kFeatureSize));
  PrintScores();
  Serial.printf(" %lu %lu\n", (unsigned long)(t1 - t0), (unsigned long)(t2 - t1));
}

void HandleFeatures(const int8_t* f) {
  uint32_t t0 = micros();
  if (!RunModel(f)) { Serial.println("X invoke failed"); return; }
  uint32_t t1 = micros();
  Serial.print('F');
  PrintScores();
  Serial.printf(" %lu\n", (unsigned long)(t1 - t0));
}

void Count(float t_sec) {
  // smoothing over the last kSmoothWindows windows (1 = none, the tuned value)
  for (int i = 0; i < kNumClasses; ++i) g_hist[g_hist_pos][i] = Prob(g_scores[i]);
  g_hist_pos = (g_hist_pos + 1) % kSmoothWindows;
  if (g_hist_n < kSmoothWindows) ++g_hist_n;
  float avg[kNumClasses];
  int c = 0;
  for (int i = 0; i < kNumClasses; ++i) {
    float s = 0;
    for (int k = 0; k < g_hist_n; ++k) s += g_hist[k][i];
    avg[i] = s / g_hist_n;
    if (avg[i] > avg[c]) c = i;
  }
  if (c == kNoiseIndex || c == kUnknownIndex || avg[c] < kThresholds[c]) { g_active = -1; return; }
  if (c != g_active && t_sec - g_last[c] >= kRefractorySec) {
    Serial.printf("E %lu %s %.3f\n", (unsigned long)(t_sec * 1000.0f + 0.5f), kClassLabels[c], avg[c]);
    g_last[c] = t_sec;
  }
  g_active = c;
}

void HandleAudio(const int16_t* s, int n) {
  if (n > kWindowSamples) { s += n - kWindowSamples; n = kWindowSamples; }
  memmove(g_ring, g_ring + n, (kWindowSamples - n) * sizeof(int16_t));
  memcpy(g_ring + kWindowSamples - n, s, n * sizeof(int16_t));
  g_new += n;
  g_filled += n;
  g_total += n;
  if (g_new >= (uint32_t)kHopSamples && g_filled >= (uint32_t)kWindowSamples) {
    g_new = 0;
    uint32_t t0 = micros();
    int frames = ComputeFeatures(g_ring);
    uint32_t t1 = micros();
    if (frames != kFeatureFrames || !RunModel(g_features)) { Serial.println("X window failed"); return; }
    uint32_t t2 = micros();
    int top = 0;
    for (int i = 1; i < kNumClasses; ++i) if (g_scores[i] > g_scores[top]) top = i;
    float t = (float)g_total / kSampleRate;
    Serial.printf("W %lu %s", (unsigned long)(t * 1000.0f + 0.5f), kClassLabels[top]);
    PrintScores();
    Serial.printf(" %lu %lu\n", (unsigned long)(t1 - t0), (unsigned long)(t2 - t1));
    Count(t);
  }
}

void PrintInfo() {
  Serial.printf("I ready model=%u arena=%d planned=%d used=%u heap=%u min_heap=%u cpu=%u baud=%lu classes=%d\n",
                g_model_len, g_arena_size, kTensorArenaSize, (unsigned)g_interpreter->arena_used_bytes(),
                (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMinFreeHeap(),
                (unsigned)getCpuFrequencyMhz(), (unsigned long)kBaud, kNumClasses);
}

// ------------------------------------------------------------------ serial packets
// One block read from the UART driver (Serial.readBytes goes byte by byte and is several times slower).
bool ReadExact(uint8_t* dst, size_t n) { return uart_read_bytes(UART_NUM_0, dst, n, pdMS_TO_TICKS(500)) == (int)n; }

void PollPacket() {
  if (Serial.available() < 5) return;
  if (Serial.read() != 'B') return;                      // resync on the 'B' 'C' header
  if (Serial.peek() != 'C') return;
  Serial.read();
  uint8_t hdr[3];
  if (!ReadExact(hdr, 3)) { Serial.println("X header timeout"); return; }
  const char type = (char)hdr[0];
  const size_t len = hdr[1] | (hdr[2] << 8);
  if (len > (size_t)kMaxPayload) { Serial.printf("X length %u\n", (unsigned)len); return; }
  uint8_t sum = 0, expect = 0;
  if (len && !ReadExact(g_packet, len)) { Serial.println("X payload timeout"); return; }
  if (!ReadExact(&expect, 1)) { Serial.println("X checksum timeout"); return; }
  for (size_t i = 0; i < len; ++i) sum += g_packet[i];
  if (sum != expect) { Serial.println("X checksum"); Serial.println("K"); return; }

  switch (type) {
    case 'P': PrintInfo(); break;
    case 'R': ResetStream(); Serial.println("K"); break;
    case 'S':   // live mode: laptop dropped <uint32> stale samples while we were busy -> restart the window
      if (len == 4) {
        uint32_t skipped;
        memcpy(&skipped, g_packet, 4);
        g_total += skipped;
        g_new = g_filled = 0;
      }
      Serial.println("K");
      break;
    case 'A': HandleAudio((const int16_t*)g_packet, len / 2); Serial.println("K"); break;
    case 'C':
      if (len != (size_t)kWindowSamples * 2) Serial.println("X clip length");
      else HandleClip((const int16_t*)g_packet);
      break;
    case 'F':
      if (len != (size_t)kFeatureSize) Serial.println("X feature length");
      else HandleFeatures((const int8_t*)g_packet);
      break;
    default: Serial.printf("X type %c\n", type);
  }
}

void Fail(const char* msg) {
  fflush(stderr);
  for (;;) { Serial.printf("X %s\n", msg); delay(2000); }
}

}  // namespace

void setup() {
  Serial.setRxBufferSize(kMaxPayload + 1024);
  Serial.begin(kBaud);
  Serial.setTimeout(300);
  // Empty the 128-byte hardware FIFO at 32 bytes, not near full: audio arrives while the model runs,
  // and a late interrupt would otherwise lose bytes.
  uart_set_rx_full_threshold(UART_NUM_0, 32);
  delay(200);

  // big buffers from the heap (static DRAM on the ESP32 is limited)
  g_packet = (uint8_t*)heap_caps_malloc(kMaxPayload + 16, MALLOC_CAP_8BIT);
  g_ring = (int16_t*)heap_caps_malloc(kWindowSamples * sizeof(int16_t), MALLOC_CAP_8BIT);
  if (!g_packet || !g_ring) Fail("out of memory");

  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) Fail("model schema version mismatch");

  static tflite::MicroMutableOpResolver<kNumOps> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddFullyConnected();
  resolver.AddMean();
  resolver.AddSoftmax();
  static fast::Resolver fast_resolver(resolver);

  // Try the planned arena first; if this TFLM version needs more, grow it and report.
  // (The ESP32 has ~300 KB free, so a bigger arena is fine here; arena_used_bytes() is the measurement.)
  static uint8_t interp_mem[sizeof(tflite::MicroInterpreter)] __attribute__((aligned(16)));
  for (g_arena_size = kTensorArenaSize; g_arena_size <= kMaxArena; g_arena_size += 8 * 1024) {
    if (g_arena) heap_caps_free(g_arena);
    g_arena = (uint8_t*)heap_caps_aligned_alloc(16, g_arena_size, MALLOC_CAP_8BIT);
    if (!g_arena) Fail("out of memory for arena");
    if (g_interpreter) g_interpreter->~MicroInterpreter();
    g_interpreter = new (interp_mem) tflite::MicroInterpreter(model, fast_resolver, g_arena, g_arena_size, &g_error_reporter);
    TfLiteStatus st = g_interpreter->AllocateTensors();
    fflush(stderr);
    if (st == kTfLiteOk) break;
  }
  if (g_arena_size > kMaxArena) Fail("AllocateTensors failed even with a large arena (see messages above)");
  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  if (g_input->type != kTfLiteInt8 || g_input->bytes != (size_t)kFeatureSize ||
      g_output->type != kTfLiteInt8 || g_output->bytes != (size_t)kNumClasses)
    Fail("unexpected model input/output");

  if (!SetupFrontend()) Fail("FrontendPopulateState failed");
  ResetStream();
  PrintInfo();
}

void loop() {
  PollPacket();
}
