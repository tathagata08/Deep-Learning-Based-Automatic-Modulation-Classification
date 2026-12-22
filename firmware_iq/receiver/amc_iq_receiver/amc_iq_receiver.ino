/**
 * AMC Phase 4 — ESP32 #2 Companion I/Q Receiver Firmware (AMC2 Protocol)
 *
 * IMPORTANT:
 *   - Separate from Phase 1 AMC1 firmware (firmware/receiver/... is untouched).
 *   - Connects to ESP32 #1 SoftAP (AMC_TRANSMITTER) with static IP 192.168.4.2.
 *   - Listens on UDP port 4210 for chunked AMC2 I/Q packets:
 *
 *       AMC2,<frame_id>,<chunk_idx>,<total_chunks>,<scale_e6>,<payload_hex>,<checksum>
 *
 *   - Validates basic AMC2 structure (7 fields, exact tag, numeric bounds,
 *     exact hex payload length matching total_chunks) WITHOUT altering bytes.
 *   - Forwards valid-structure AMC2 chunks verbatim over USB serial at 115200 baud
 *     so transport/iq_protocol.py::SerialIQReceiver verifies checksums and
 *     reassembles ordered [2, 1024] I/Q frames on the laptop.
 *   - Does NOT fabricate missing chunks. Prefixes all diagnostics with '#'.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ---------------------------------------------------------------------------
// Fixed Network & Serial Configuration (matches Phase 1 & AMC2 spec)
// ---------------------------------------------------------------------------
static const char *WIFI_SSID = "AMC_TRANSMITTER";
static const char *WIFI_PASSWORD = "amc12345";

static const IPAddress RECEIVER_IP(192, 168, 4, 2);
static const IPAddress GATEWAY_IP(192, 168, 4, 1);
static const IPAddress SUBNET_MASK(255, 255, 255, 0);

static const uint16_t UDP_PORT = 4210;
static const uint32_t SERIAL_BAUD = 115200;

static const size_t SAMPLE_LENGTH = 1024;
static const size_t RX_BUFFER_SIZE = 384; // AMC2 chunk (total_chunks=16) is ~282 bytes

static const unsigned long WIFI_RETRY_INTERVAL_MS = 5000;
static const unsigned long DISCONNECTED_LOG_INTERVAL_MS = 5000;
static const unsigned long IDLE_STATUS_DELAY_MS = 5000;

// ---------------------------------------------------------------------------
// State & Counters
// ---------------------------------------------------------------------------
WiFiUDP udp;

static bool wifiConnected = false;
static bool udpListening = false;
static unsigned long lastWifiAttemptMs = 0;
static unsigned long lastDisconnectedLogMs = 0;
static unsigned long lastChunkRxMs = 0;
static bool idleStatusPrinted = true;

static uint32_t forwardedChunks = 0;
static uint32_t malformedChunks = 0;
static uint32_t oversizedChunks = 0;

// ---------------------------------------------------------------------------
// Parsing & Validation Helpers (non-mutating)
// ---------------------------------------------------------------------------
static bool isAsciiDigit(char c) {
  return (c >= '0' && c <= '9');
}

static bool isAsciiHex(char c) {
  return (c >= '0' && c <= '9') ||
         (c >= 'A' && c <= 'F') ||
         (c >= 'a' && c <= 'f');
}

static bool readUintField(const char *&p, uint32_t &outVal, char terminator) {
  const char *start = p;
  uint64_t val = 0;
  while (isAsciiDigit(*p)) {
    val = val * 10ULL + static_cast<uint64_t>(*p - '0');
    if (val > 0xFFFFFFFFULL) {
      return false;
    }
    ++p;
  }
  if (p == start || *p != terminator) {
    return false;
  }
  outVal = static_cast<uint32_t>(val);
  if (terminator != '\0') {
    ++p; // Advance past separator
  }
  return true;
}

/**
 * Validates basic AMC2 structure without mutating input:
 *   AMC2,<frame_id>,<chunk_idx>,<total_chunks>,<scale_e6>,<payload_hex>,<checksum>
 *
 * Checksum accuracy is intentionally verified on the laptop by iq_protocol.py
 * (keeping receiver fast and allowing honest corruption reporting).
 */
static bool validateAmc2Structure(const char *packet) {
  if (packet == nullptr || strncmp(packet, "AMC2,", 5) != 0) {
    return false;
  }

  const char *p = packet + 5;
  uint32_t frameId = 0;
  uint32_t chunkIdx = 0;
  uint32_t totalChunks = 0;
  uint32_t scaleE6 = 0;
  uint32_t checksum = 0;

  if (!readUintField(p, frameId, ',')) return false;
  if (!readUintField(p, chunkIdx, ',')) return false;
  if (!readUintField(p, totalChunks, ',')) return false;
  if (!readUintField(p, scaleE6, ',')) return false;

  if (totalChunks == 0 || (SAMPLE_LENGTH % totalChunks) != 0) return false;
  if (chunkIdx >= totalChunks) return false;
  if (scaleE6 == 0) return false;

  size_t expectedHexLen = 2U * 2U * (SAMPLE_LENGTH / totalChunks); // 2 ch * 2 hex/byte
  for (size_t i = 0; i < expectedHexLen; ++i) {
    if (!isAsciiHex(*p)) return false;
    ++p;
  }
  if (*p != ',') return false;
  ++p;

  if (!readUintField(p, checksum, '\0')) return false;
  if (checksum > 65535U) return false;

  return true;
}

static void drainCurrentUdpPacket() {
  uint8_t discard[64];
  while (udp.available() > 0) {
    int n = udp.read(discard, sizeof(discard));
    if (n <= 0) break;
  }
}

static void initiateWifiConnection() {
  WiFi.disconnect(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);

  if (!WiFi.config(RECEIVER_IP, GATEWAY_IP, SUBNET_MASK)) {
    Serial.println("# WARN: Static IP config failed");
  }
  Serial.printf("# Connecting to Wi-Fi '%s'...\n", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  lastWifiAttemptMs = millis();
}

static void handleWifiState(unsigned long now) {
  wl_status_t status = WiFi.status();

  if (status == WL_CONNECTED) {
    if (!wifiConnected) {
      wifiConnected = true;
      Serial.println("# Wi-Fi connected");
      Serial.printf("# Local IP : %s\n", WiFi.localIP().toString().c_str());
      Serial.printf("# RSSI     : %ld dBm\n", static_cast<long>(WiFi.RSSI()));
    }
    if (!udpListening) {
      if (udp.begin(UDP_PORT) == 1) {
        udpListening = true;
        Serial.printf("# Listening for AMC2 UDP chunks on port %u\n", static_cast<unsigned>(UDP_PORT));
      } else {
        Serial.printf("# ERROR: udp.begin(%u) failed\n", static_cast<unsigned>(UDP_PORT));
      }
    }
  } else {
    if (wifiConnected) {
      wifiConnected = false;
      Serial.printf("# WARN: Wi-Fi disconnected (status=%d)\n", static_cast<int>(status));
    }
    if (udpListening) {
      udp.stop();
      udpListening = false;
    }
    if (now - lastWifiAttemptMs >= WIFI_RETRY_INTERVAL_MS) {
      lastWifiAttemptMs = now;
      WiFi.reconnect();
    }
    if (now - lastDisconnectedLogMs >= DISCONNECTED_LOG_INTERVAL_MS) {
      lastDisconnectedLogMs = now;
      Serial.printf("# Waiting for Wi-Fi '%s' (status=%d)...\n", WIFI_SSID, static_cast<int>(status));
    }
  }
}

static void processIncomingChunks(unsigned long now) {
  char rxBuf[RX_BUFFER_SIZE];
  int packetSize;

  while ((packetSize = udp.parsePacket()) > 0) {
    if (packetSize >= static_cast<int>(sizeof(rxBuf))) {
      ++oversizedChunks;
      drainCurrentUdpPacket();
      Serial.printf("# WARN: Dropped oversized UDP packet (size=%d)\n", packetSize);
      continue;
    }

    int bytesRead = udp.read(reinterpret_cast<uint8_t *>(rxBuf), sizeof(rxBuf) - 1);
    if (bytesRead <= 0) continue;
    rxBuf[bytesRead] = '\0';

    while (bytesRead > 0 && (rxBuf[bytesRead - 1] == '\n' || rxBuf[bytesRead - 1] == '\r')) {
      rxBuf[--bytesRead] = '\0';
    }
    if (udp.available() > 0) {
      drainCurrentUdpPacket();
    }

    if (!validateAmc2Structure(rxBuf)) {
      ++malformedChunks;
      Serial.printf("# WARN: Dropped malformed AMC2 chunk (len=%d)\n", bytesRead);
      continue;
    }

    Serial.println(rxBuf);
    ++forwardedChunks;
    lastChunkRxMs = now;
    idleStatusPrinted = false;
  }
}

// ---------------------------------------------------------------------------
// Arduino Lifecycle
// ---------------------------------------------------------------------------
void setup() {
  // Expand serial TX buffer above the 282-byte AMC2 line size to avoid stalls.
  Serial.setTxBufferSize(1024);
  Serial.begin(SERIAL_BAUD);
  delay(300);

  Serial.println();
  Serial.println("# AMC Phase 4 — ESP32 #2 AMC2 I/Q Receiver Booting");
  Serial.printf("# Serial baud: %lu\n", static_cast<unsigned long>(SERIAL_BAUD));
  initiateWifiConnection();
  lastDisconnectedLogMs = millis();
}

void loop() {
  unsigned long now = millis();
  handleWifiState(now);

  if (udpListening) {
    processIncomingChunks(now);

    if (!idleStatusPrinted &&
        forwardedChunks > 0 &&
        (now - lastChunkRxMs >= IDLE_STATUS_DELAY_MS)) {
      idleStatusPrinted = true;
      Serial.printf("# RX STATUS: forwarded=%lu, malformed=%lu, oversized=%lu, RSSI=%ld dBm\n",
                    static_cast<unsigned long>(forwardedChunks),
                    static_cast<unsigned long>(malformedChunks),
                    static_cast<unsigned long>(oversizedChunks),
                    static_cast<long>(WiFi.RSSI()));
    }
  } else {
    delay(20);
  }
}
