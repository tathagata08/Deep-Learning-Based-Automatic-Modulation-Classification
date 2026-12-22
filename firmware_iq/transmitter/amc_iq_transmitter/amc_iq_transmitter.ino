/**
 * AMC Phase 4 — ESP32 #1 Companion I/Q Transmitter Firmware (AMC2 Protocol)
 *
 * IMPORTANT:
 *   - Separate from Phase 1 AMC1 firmware (firmware/transmitter/... is untouched).
 *   - Generates fresh, randomized synthetic baseband I/Q frames (2 x 1024)
 *     cycling across BPSK, QPSK, 8PSK, 16-QAM, and 64-QAM using the exact
 *     same constellation normalization, RRC pulse shaping (sps=8, beta=0.35,
 *     span=8, 65 taps), random phase, mild CFO, and AWGN model as Phase 2.
 *   - Quantizes each frame to signed int8 (2,048 raw bytes) and sends 16 UDP
 *     chunks to 192.168.4.2:4210 using the exact Python AMC2 protocol:
 *
 *       AMC2,<frame_id>,<chunk_idx>,<total_chunks>,<scale_e6>,<payload_hex>,<checksum>
 *
 *   - Does NOT include the true modulation label in the UDP packet, so laptop
 *     classification is genuinely blind.
 *   - This is software-defined baseband transport over Wi-Fi UDP, NOT native
 *     RF ADC capture from the ESP32 radio.
 *   - Diagnostic messages on USB serial are prefixed with '#'.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_system.h>
#include <math.h>

// ---------------------------------------------------------------------------
// Fixed Network & Transport Configuration (matches Phase 1 & AMC2 spec)
// ---------------------------------------------------------------------------
static const char *WIFI_SSID = "AMC_TRANSMITTER";
static const char *WIFI_PASSWORD = "amc12345";
static const uint8_t WIFI_CHANNEL = 1;
static const uint8_t MAX_AP_CLIENTS = 2;

static const IPAddress AP_IP(192, 168, 4, 1);
static const IPAddress AP_GATEWAY(192, 168, 4, 1);
static const IPAddress SUBNET_MASK(255, 255, 255, 0);
static const IPAddress RECEIVER_IP(192, 168, 4, 2);

static const uint16_t UDP_PORT = 4210;
static const uint32_t SERIAL_BAUD = 115200;

// ---------------------------------------------------------------------------
// AMC2 Frame & DSP Constants (MUST match transport/iq_protocol.py exactly)
// ---------------------------------------------------------------------------
static const size_t SAMPLE_LENGTH = 1024;
static const size_t TOTAL_CHUNKS = 16;
static const size_t SAMPLES_PER_CHUNK = SAMPLE_LENGTH / TOTAL_CHUNKS; // 64
static const size_t RAW_BYTES_PER_CHUNK = SAMPLES_PER_CHUNK * 2;      // 128

static const size_t SPS = 8;
static const float RRC_BETA = 0.35f;
static const size_t RRC_SPAN = 8;
static const size_t RRC_TAPS = SPS * RRC_SPAN + 1; // 65
static const size_t NUM_SYMBOLS = (SAMPLE_LENGTH / SPS) + RRC_SPAN + 4; // 140
static const size_t VALID_LEN = NUM_SYMBOLS * SPS - RRC_TAPS + 1;       // 1056
static const float MAX_CFO = 0.0003f;
static const float NORM_EPS = 1e-12f;
static const float PI_F = 3.14159265358979323846f;

// Timing tuned safely for 115200 baud serial (~24.6 ms min wire time per 282 B chunk)
static const unsigned long CLIENT_STABILIZE_MS = 3000;
static const unsigned long CHUNK_INTERVAL_MS = 35;     // ~560 ms per 16-chunk frame
static const unsigned long INTER_FRAME_DELAY_MS = 450; // ~1.01 s total frame period
static const unsigned long STATUS_INTERVAL_MS = 5000;

static const char *CLASS_NAMES[5] = {"BPSK", "QPSK", "8PSK", "16-QAM", "64-QAM"};
static const float SNR_SCHEDULE_DB[5] = {16.0f, 14.0f, 12.0f, 18.0f, 10.0f};

// ---------------------------------------------------------------------------
// Global Buffers (static allocation avoids heap fragmentation)
// ---------------------------------------------------------------------------
WiFiUDP udp;

static float rrcTaps[RRC_TAPS];
static float symI[NUM_SYMBOLS];
static float symQ[NUM_SYMBOLS];
static float frameI[SAMPLE_LENGTH];
static float frameQ[SAMPLE_LENGTH];
static int8_t qI[SAMPLE_LENGTH];
static int8_t qQ[SAMPLE_LENGTH];
static uint32_t currentScaleE6 = 1;

enum TxState {
  STATE_WAITING_FOR_CLIENT,
  STATE_STABILIZING,
  STATE_SENDING_FRAME,
  STATE_INTER_FRAME_GAP
};

static TxState state = STATE_WAITING_FOR_CLIENT;
static uint32_t frameId = 0;
static size_t chunkIdx = 0;
static uint32_t framesCompleted = 0;
static uint32_t chunkSendFailures = 0;
static unsigned long stateStartMs = 0;
static unsigned long lastChunkMs = 0;
static unsigned long lastStatusMs = 0;

// ---------------------------------------------------------------------------
// Random Helpers (hardware TRNG via esp_random)
// ---------------------------------------------------------------------------
static float randUniform01() {
  // 24-bit mantissa precision in [0, 1)
  return static_cast<float>(esp_random() & 0x00FFFFFFU) / 16777216.0f;
}

static uint32_t randInt(uint32_t upperExclusive) {
  return (upperExclusive == 0) ? 0 : (esp_random() % upperExclusive);
}

static float randNormal() {
  float u1 = randUniform01();
  if (u1 < 1e-7f) u1 = 1e-7f;
  float u2 = randUniform01();
  return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * PI_F * u2);
}

// ---------------------------------------------------------------------------
// DSP Pipeline (matches dataset/generate_dataset.py)
// ---------------------------------------------------------------------------
static void initRrcFilter() {
  float half = static_cast<float>(RRC_TAPS - 1) / 2.0f;
  double energy = 0.0;

  for (size_t i = 0; i < RRC_TAPS; ++i) {
    double t = (static_cast<double>(i) - static_cast<double>(half)) / static_cast<double>(SPS);
    double b = static_cast<double>(RRC_BETA);
    double val;

    if (fabs(t) < 1e-12) {
      val = 1.0 + b * (4.0 / M_PI - 1.0);
    } else if (fabs(fabs(t) - 1.0 / (4.0 * b)) < 1e-12) {
      double t1 = (1.0 + 2.0 / M_PI) * sin(M_PI / (4.0 * b));
      double t2 = (1.0 - 2.0 / M_PI) * cos(M_PI / (4.0 * b));
      val = (b / sqrt(2.0)) * (t1 + t2);
    } else {
      double num = sin(M_PI * t * (1.0 - b)) + 4.0 * b * t * cos(M_PI * t * (1.0 + b));
      double den = M_PI * t * (1.0 - pow(4.0 * b * t, 2.0));
      val = num / den;
    }
    rrcTaps[i] = static_cast<float>(val);
    energy += val * val;
  }

  float invNorm = 1.0f / static_cast<float>(sqrt(energy));
  for (size_t i = 0; i < RRC_TAPS; ++i) {
    rrcTaps[i] *= invNorm;
  }
}

static void drawSymbol(uint8_t clsIdx, float &outI, float &outQ) {
  static const float QAM16_NORM = 1.0f / 3.16227766f; // 1 / sqrt(10)
  static const float QAM64_NORM = 1.0f / 6.48074070f; // 1 / sqrt(42)

  switch (clsIdx) {
    case 0: { // BPSK
      outI = (randInt(2) == 0) ? -1.0f : 1.0f;
      outQ = 0.0f;
      break;
    }
    case 1: { // QPSK
      static const float INV_SQRT2 = 0.70710678f;
      outI = ((randInt(2) == 0) ? -1.0f : 1.0f) * INV_SQRT2;
      outQ = ((randInt(2) == 0) ? -1.0f : 1.0f) * INV_SQRT2;
      break;
    }
    case 2: { // 8PSK
      uint32_t k = randInt(8);
      float ang = 2.0f * PI_F * static_cast<float>(k) / 8.0f;
      outI = cosf(ang);
      outQ = sinf(ang);
      break;
    }
    case 3: { // 16-QAM
      static const float LVL16[4] = {-3.0f, -1.0f, 1.0f, 3.0f};
      outI = LVL16[randInt(4)] * QAM16_NORM;
      outQ = LVL16[randInt(4)] * QAM16_NORM;
      break;
    }
    default: { // 64-QAM
      static const float LVL64[8] = {-7.0f, -5.0f, -3.0f, -1.0f, 1.0f, 3.0f, 5.0f, 7.0f};
      outI = LVL64[randInt(8)] * QAM64_NORM;
      outQ = LVL64[randInt(8)] * QAM64_NORM;
      break;
    }
  }
}

static void generateQuantizedFrame(uint8_t clsIdx, float snrDb) {
  for (size_t s = 0; s < NUM_SYMBOLS; ++s) {
    drawSymbol(clsIdx, symI[s], symQ[s]);
  }

  // Valid-mode RRC pulse shaping (polyphase: only non-zero upsampled taps summed)
  // Symmetric filter allows indexing h[p] directly over m + p in [0, NUM_SYMBOLS*SPS).
  size_t maxOffset = VALID_LEN - SAMPLE_LENGTH;
  size_t offset = randInt(static_cast<uint32_t>(maxOffset + 1));

  for (size_t n = 0; n < SAMPLE_LENGTH; ++n) {
    size_t m = offset + n;
    // First p >= 0 such that (m + p) % SPS == 0
    size_t rem = m % SPS;
    size_t pStart = (rem == 0) ? 0 : (SPS - rem);
    float accI = 0.0f;
    float accQ = 0.0f;
    for (size_t p = pStart; p < RRC_TAPS; p += SPS) {
      size_t symIdx = (m + p) / SPS;
      float tap = rrcTaps[p];
      accI += symI[symIdx] * tap;
      accQ += symQ[symIdx] * tap;
    }
    frameI[n] = accI;
    frameQ[n] = accQ;
  }

  // Apply random carrier phase + mild CFO and measure clean power
  float phase0 = randUniform01() * 2.0f * PI_F;
  float cfo = (randUniform01() * 2.0f - 1.0f) * MAX_CFO;
  double pwrSum = 0.0;

  for (size_t n = 0; n < SAMPLE_LENGTH; ++n) {
    float ang = phase0 + 2.0f * PI_F * cfo * static_cast<float>(n);
    float ca = cosf(ang);
    float sa = sinf(ang);
    float ri = frameI[n] * ca - frameQ[n] * sa;
    float rq = frameI[n] * sa + frameQ[n] * ca;
    frameI[n] = ri;
    frameQ[n] = rq;
    pwrSum += static_cast<double>(ri) * ri + static_cast<double>(rq) * rq;
  }

  float sigRms = sqrtf(static_cast<float>(pwrSum / SAMPLE_LENGTH) + NORM_EPS);
  float snrLin = powf(10.0f, snrDb / 10.0f);
  float sigma = sqrtf(1.0f / (2.0f * snrLin));

  // Normalize clean signal to unit RMS, add complex AWGN, and track max |sample|
  float maxAbs = 0.0f;
  for (size_t n = 0; n < SAMPLE_LENGTH; ++n) {
    float vi = frameI[n] / sigRms + sigma * randNormal();
    float vq = frameQ[n] / sigRms + sigma * randNormal();
    frameI[n] = vi;
    frameQ[n] = vq;
    float ai = fabsf(vi);
    float aq = fabsf(vq);
    if (ai > maxAbs) maxAbs = ai;
    if (aq > maxAbs) maxAbs = aq;
  }

  // Signed int8 quantization matching transport/iq_protocol.py::quantize_iq_int8
  float scale = maxAbs / 127.0f;
  if (scale < 1e-6f) scale = 1e-6f;
  long rounded = lroundf(scale * 1000000.0f);
  currentScaleE6 = (rounded < 1L) ? 1UL : static_cast<uint32_t>(rounded);
  float actualScale = static_cast<float>(currentScaleE6) / 1000000.0f;

  for (size_t n = 0; n < SAMPLE_LENGTH; ++n) {
    long qiVal = lrintf(frameI[n] / actualScale);
    long qqVal = lrintf(frameQ[n] / actualScale);
    if (qiVal < -127L) qiVal = -127L;
    if (qiVal > 127L) qiVal = 127L;
    if (qqVal < -127L) qqVal = -127L;
    if (qqVal > 127L) qqVal = 127L;
    qI[n] = static_cast<int8_t>(qiVal);
    qQ[n] = static_cast<int8_t>(qqVal);
  }
}

// ---------------------------------------------------------------------------
// AMC2 Packet Formatting & Transmission
// ---------------------------------------------------------------------------
static bool sendChunk(uint32_t fId, size_t cIdx) {
  static const char HEX_DIGITS[] = "0123456789ABCDEF";
  char hexBuf[RAW_BYTES_PER_CHUNK * 2 + 1];
  char pktBuf[384];
  uint32_t checksum = 0;
  size_t s0 = cIdx * SAMPLES_PER_CHUNK;

  // First 64 bytes: I samples (int8 two's complement); next 64 bytes: Q samples
  for (size_t k = 0; k < SAMPLES_PER_CHUNK; ++k) {
    uint8_t b = static_cast<uint8_t>(qI[s0 + k]);
    checksum += b;
    hexBuf[k * 2] = HEX_DIGITS[(b >> 4) & 0x0FU];
    hexBuf[k * 2 + 1] = HEX_DIGITS[b & 0x0FU];
  }
  for (size_t k = 0; k < SAMPLES_PER_CHUNK; ++k) {
    uint8_t b = static_cast<uint8_t>(qQ[s0 + k]);
    checksum += b;
    size_t pos = (SAMPLES_PER_CHUNK + k) * 2;
    hexBuf[pos] = HEX_DIGITS[(b >> 4) & 0x0FU];
    hexBuf[pos + 1] = HEX_DIGITS[b & 0x0FU];
  }
  hexBuf[RAW_BYTES_PER_CHUNK * 2] = '\0';
  checksum %= 65536U;

  int len = snprintf(pktBuf, sizeof(pktBuf),
                     "AMC2,%lu,%u,%u,%lu,%s,%lu",
                     static_cast<unsigned long>(fId),
                     static_cast<unsigned>(cIdx),
                     static_cast<unsigned>(TOTAL_CHUNKS),
                     static_cast<unsigned long>(currentScaleE6),
                     hexBuf,
                     static_cast<unsigned long>(checksum));
  if (len <= 0 || static_cast<size_t>(len) >= sizeof(pktBuf)) {
    Serial.printf("# ERROR: AMC2 format overflow frame=%lu chunk=%u\n",
                  static_cast<unsigned long>(fId),
                  static_cast<unsigned>(cIdx));
    return false;
  }

  if (udp.beginPacket(RECEIVER_IP, UDP_PORT) != 1) {
    return false;
  }
  size_t written = udp.write(reinterpret_cast<const uint8_t *>(pktBuf), static_cast<size_t>(len));
  int endOk = udp.endPacket();
  return (written == static_cast<size_t>(len) && endOk == 1);
}

static void startAccessPoint() {
  WiFi.disconnect(true);
  WiFi.mode(WIFI_AP);
  WiFi.setSleep(false);

  if (!WiFi.softAPConfig(AP_IP, AP_GATEWAY, SUBNET_MASK)) {
    Serial.println("# WARN: softAPConfig returned false");
  }
  if (!WiFi.softAP(WIFI_SSID, WIFI_PASSWORD, WIFI_CHANNEL, 0, MAX_AP_CLIENTS)) {
    Serial.println("# ERROR: softAP failed!");
    return;
  }

  Serial.println("# AMC2 I/Q Transmitter AP started");
  Serial.printf("# SSID      : %s\n", WIFI_SSID);
  Serial.printf("# AP IP     : %s\n", WiFi.softAPIP().toString().c_str());
  Serial.printf("# Target    : %s:%u\n", RECEIVER_IP.toString().c_str(), static_cast<unsigned>(UDP_PORT));
  Serial.printf("# Chunking  : %u chunks x %u B (interval=%lu ms, gap=%lu ms)\n",
                static_cast<unsigned>(TOTAL_CHUNKS),
                static_cast<unsigned>(RAW_BYTES_PER_CHUNK),
                CHUNK_INTERVAL_MS,
                INTER_FRAME_DELAY_MS);
  udp.begin(UDP_PORT);
}

static void beginNextFrame() {
  uint8_t clsIdx = static_cast<uint8_t>(frameId % 5);
  float snrDb = SNR_SCHEDULE_DB[(frameId / 5) % 5];
  generateQuantizedFrame(clsIdx, snrDb);
  chunkIdx = 0;
  lastChunkMs = millis() - CHUNK_INTERVAL_MS;
  // Ground truth logged ONLY on TX USB serial (NOT sent over Wi-Fi UDP).
  Serial.printf("# TX Frame %lu | mod=%s | snr=%+.0f dB | scale_e6=%lu\n",
                static_cast<unsigned long>(frameId),
                CLASS_NAMES[clsIdx],
                snrDb,
                static_cast<unsigned long>(currentScaleE6));
  state = STATE_SENDING_FRAME;
}

// ---------------------------------------------------------------------------
// Arduino Lifecycle
// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(400);

  Serial.println();
  Serial.println("# AMC Phase 4 — ESP32 #1 AMC2 I/Q Transmitter Booting");
  initRrcFilter();
  Serial.printf("# RRC filter initialized (%u taps, sps=%u, beta=%.2f)\n",
                static_cast<unsigned>(RRC_TAPS),
                static_cast<unsigned>(SPS),
                RRC_BETA);
  startAccessPoint();
  state = STATE_WAITING_FOR_CLIENT;
  lastStatusMs = millis();
}

void loop() {
  unsigned long now = millis();
  uint8_t stations = WiFi.softAPgetStationNum();

  switch (state) {
    case STATE_WAITING_FOR_CLIENT:
      if (stations > 0) {
        stateStartMs = now;
        state = STATE_STABILIZING;
        Serial.printf("# Receiver connected. Stabilizing for %lu ms...\n", CLIENT_STABILIZE_MS);
      } else if (now - lastStatusMs >= STATUS_INTERVAL_MS) {
        lastStatusMs = now;
        Serial.println("# Waiting for ESP32 #2 receiver...");
      }
      delay(20);
      break;

    case STATE_STABILIZING:
      if (stations == 0) {
        state = STATE_WAITING_FOR_CLIENT;
        Serial.println("# WARN: Receiver disconnected during stabilization");
        break;
      }
      if (now - stateStartMs >= CLIENT_STABILIZE_MS) {
        beginNextFrame();
      }
      delay(10);
      break;

    case STATE_SENDING_FRAME:
      if (stations == 0) {
        state = STATE_WAITING_FOR_CLIENT;
        Serial.printf("# WARN: Receiver disconnected during frame %lu chunk %u\n",
                      static_cast<unsigned long>(frameId),
                      static_cast<unsigned>(chunkIdx));
        break;
      }

      if (now - lastChunkMs >= CHUNK_INTERVAL_MS) {
        lastChunkMs = now;
        if (!sendChunk(frameId, chunkIdx)) {
          ++chunkSendFailures;
        }
        ++chunkIdx;

        if (chunkIdx >= TOTAL_CHUNKS) {
          ++framesCompleted;
          ++frameId;
          stateStartMs = now;
          state = STATE_INTER_FRAME_GAP;
          if (framesCompleted % 5 == 0) {
            Serial.printf("# TX STATUS: frames=%lu, chunk_fail=%lu\n",
                          static_cast<unsigned long>(framesCompleted),
                          static_cast<unsigned long>(chunkSendFailures));
          }
        }
      }
      break;

    case STATE_INTER_FRAME_GAP:
      if (stations == 0) {
        state = STATE_WAITING_FOR_CLIENT;
        Serial.println("# WARN: Receiver disconnected between frames");
        break;
      }
      if (now - stateStartMs >= INTER_FRAME_DELAY_MS) {
        beginNextFrame();
      }
      delay(5);
      break;
  }
}
