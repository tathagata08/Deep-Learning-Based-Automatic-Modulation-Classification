/**
 * AMC Phase 1 — ESP32 #1 Transmitter Firmware
 *
 * Role:
 *   - Creates a Wi-Fi Access Point (AMC_TRANSMITTER / 192.168.4.1).
 *   - Waits for ESP32 #2 (Receiver) to connect.
 *   - Generates 1,000 deterministic ASCII test packets (seq 0..999).
 *   - Transmits packets via UDP to 192.168.4.2:4210 at 20 ms intervals.
 *
 * Packet Format:
 *   AMC1,<sequence_number>,<payload_hex>,<checksum>
 *   - payload[i] = (sequence_number + i) & 0xFF   for i = 0..31
 *   - payload_hex: 64 uppercase hexadecimal characters (32 bytes)
 *   - checksum: sum(payload[0..31]) % 65536 (decimal)
 *
 * Diagnostic messages on USB serial are prefixed with '#'.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ---------------------------------------------------------------------------
// Fixed Network & Test Configuration (Phase 1)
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

static const uint32_t TOTAL_PACKETS = 1000;
static const size_t PAYLOAD_SIZE = 32;
static const unsigned long PACKET_INTERVAL_MS = 20;
// Allows the receiver time to finalize static IP and udp.begin() after link-up.
static const unsigned long CLIENT_STABILIZE_MS = 3000;
static const unsigned long STATUS_PRINT_INTERVAL_MS = 5000;

// ---------------------------------------------------------------------------
// State & Counters
// ---------------------------------------------------------------------------
enum TxState {
  STATE_WAITING_FOR_CLIENT,
  STATE_STABILIZING,
  STATE_TRANSMITTING,
  STATE_DONE
};

WiFiUDP udp;
TxState currentState = STATE_WAITING_FOR_CLIENT;

uint32_t nextSeq = 0;
uint32_t packetsSentOk = 0;
uint32_t packetsSendFailed = 0;
uint32_t disconnectEvents = 0;

unsigned long stabilizeStartMs = 0;
unsigned long lastTxMs = 0;
unsigned long txRunStartMs = 0;
unsigned long lastStatusMs = 0;

// ---------------------------------------------------------------------------
// Helper Functions
// ---------------------------------------------------------------------------

/**
 * Generates a deterministic 32-byte payload, encodes it as 64 uppercase hex
 * characters, computes checksum = sum(payload) % 65536, and formats the
 * complete AMC1 ASCII packet into outBuf.
 *
 * Returns the formatted length (> 0) on success, or -1 on truncation error.
 */
static int buildAmcPacket(uint32_t seq, char *outBuf, size_t outBufSize) {
  static const char HEX_DIGITS[] = "0123456789ABCDEF";
  char payloadHex[PAYLOAD_SIZE * 2 + 1];
  uint32_t checksum = 0;

  for (size_t i = 0; i < PAYLOAD_SIZE; ++i) {
    uint8_t value = static_cast<uint8_t>((seq + i) & 0xFFU);
    checksum += value;
    payloadHex[i * 2] = HEX_DIGITS[(value >> 4) & 0x0FU];
    payloadHex[i * 2 + 1] = HEX_DIGITS[value & 0x0FU];
  }
  payloadHex[PAYLOAD_SIZE * 2] = '\0';
  checksum %= 65536U;

  int written = snprintf(outBuf,
                         outBufSize,
                         "AMC1,%lu,%s,%lu",
                         static_cast<unsigned long>(seq),
                         payloadHex,
                         static_cast<unsigned long>(checksum));

  if (written <= 0 || static_cast<size_t>(written) >= outBufSize) {
    return -1;
  }
  return written;
}

static bool sendPacket(uint32_t seq) {
  char packetBuf[128];
  int len = buildAmcPacket(seq, packetBuf, sizeof(packetBuf));
  if (len <= 0) {
    Serial.printf("# ERROR: Failed to format packet seq=%lu\n",
                  static_cast<unsigned long>(seq));
    return false;
  }

  if (udp.beginPacket(RECEIVER_IP, UDP_PORT) != 1) {
    Serial.printf("# ERROR: udp.beginPacket failed for seq=%lu\n",
                  static_cast<unsigned long>(seq));
    return false;
  }

  size_t written = udp.write(reinterpret_cast<const uint8_t *>(packetBuf),
                             static_cast<size_t>(len));
  int endOk = udp.endPacket();

  if (written != static_cast<size_t>(len) || endOk != 1) {
    Serial.printf("# ERROR: UDP send failed for seq=%lu (written=%u/%d, end=%d)\n",
                  static_cast<unsigned long>(seq),
                  static_cast<unsigned>(written),
                  len,
                  endOk);
    return false;
  }
  return true;
}

static void printFinalStats(unsigned long elapsedMs) {
  double elapsedSec = static_cast<double>(elapsedMs) / 1000.0;
  double ratePps = (elapsedSec > 0.0)
                       ? (static_cast<double>(packetsSentOk) / elapsedSec)
                       : 0.0;

  Serial.println("# ==============================================");
  Serial.println("# AMC PHASE 1 — TRANSMITTER SUMMARY");
  Serial.println("# ==============================================");
  Serial.printf("# Total Target Packets : %lu\n",
                static_cast<unsigned long>(TOTAL_PACKETS));
  Serial.printf("# Packets Sent OK      : %lu\n",
                static_cast<unsigned long>(packetsSentOk));
  Serial.printf("# Send Failures        : %lu\n",
                static_cast<unsigned long>(packetsSendFailed));
  Serial.printf("# Disconnect Events    : %lu\n",
                static_cast<unsigned long>(disconnectEvents));
  Serial.printf("# Elapsed Time         : %.3f s\n", elapsedSec);
  Serial.printf("# Effective TX Rate    : %.2f pkt/s\n", ratePps);
  Serial.println("# Status               : COMPLETE (press EN/RST to re-run)");
  Serial.println("# ==============================================");
}

static void startAccessPoint() {
  WiFi.disconnect(true);
  WiFi.mode(WIFI_AP);
  // Disable Wi-Fi modem sleep to keep UDP packet timing consistent.
  WiFi.setSleep(false);

  if (!WiFi.softAPConfig(AP_IP, AP_GATEWAY, SUBNET_MASK)) {
    Serial.println("# WARN: WiFi.softAPConfig returned false");
  }

  bool apOk = WiFi.softAP(WIFI_SSID, WIFI_PASSWORD, WIFI_CHANNEL, 0, MAX_AP_CLIENTS);
  if (!apOk) {
    Serial.println("# ERROR: Failed to start Wi-Fi Access Point!");
    return;
  }

  // Re-check AP IP to confirm 192.168.4.1 is active.
  IPAddress activeIp = WiFi.softAPIP();
  Serial.println("# Access Point started");
  Serial.printf("# SSID       : %s\n", WIFI_SSID);
  Serial.printf("# AP IP      : %s\n", activeIp.toString().c_str());
  Serial.printf("# Target IP  : %s:%u\n",
                RECEIVER_IP.toString().c_str(),
                static_cast<unsigned>(UDP_PORT));
  Serial.printf("# Packets    : %lu (interval=%lu ms)\n",
                static_cast<unsigned long>(TOTAL_PACKETS),
                PACKET_INTERVAL_MS);

  if (activeIp != AP_IP) {
    Serial.printf("# WARN: Expected AP IP %s but got %s\n",
                  AP_IP.toString().c_str(),
                  activeIp.toString().c_str());
  }

  if (udp.begin(UDP_PORT) == 1) {
    Serial.printf("# UDP socket bound to port %u\n", static_cast<unsigned>(UDP_PORT));
  } else {
    Serial.printf("# WARN: udp.begin(%u) returned 0\n", static_cast<unsigned>(UDP_PORT));
  }
}

// ---------------------------------------------------------------------------
// Arduino Lifecycle
// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(500);

  Serial.println();
  Serial.println("# AMC Phase 1 — ESP32 #1 Transmitter Booting");
  startAccessPoint();

  currentState = STATE_WAITING_FOR_CLIENT;
  lastStatusMs = millis();
  Serial.println("# Waiting for receiver station to connect...");
}

void loop() {
  unsigned long now = millis();
  uint8_t stations = WiFi.softAPgetStationNum();

  switch (currentState) {
    case STATE_WAITING_FOR_CLIENT:
      if (stations > 0) {
        stabilizeStartMs = now;
        currentState = STATE_STABILIZING;
        Serial.printf("# Receiver connected (stations=%u). Stabilizing for %lu ms...\n",
                      static_cast<unsigned>(stations),
                      CLIENT_STABILIZE_MS);
      } else if (now - lastStatusMs >= STATUS_PRINT_INTERVAL_MS) {
        lastStatusMs = now;
        Serial.println("# Waiting for receiver station...");
      }
      delay(20);
      break;

    case STATE_STABILIZING:
      if (stations == 0) {
        ++disconnectEvents;
        currentState = STATE_WAITING_FOR_CLIENT;
        lastStatusMs = now;
        Serial.println("# WARN: Receiver disconnected during stabilization; waiting...");
        break;
      }
      if (now - stabilizeStartMs >= CLIENT_STABILIZE_MS) {
        if (nextSeq == 0) {
          txRunStartMs = now;
          Serial.println("# Starting transmission of packets 0..999");
        } else {
          Serial.printf("# Resuming transmission from seq=%lu\n",
                        static_cast<unsigned long>(nextSeq));
        }
        // Trigger immediate transmission of the next packet.
        lastTxMs = now - PACKET_INTERVAL_MS;
        currentState = STATE_TRANSMITTING;
      }
      delay(10);
      break;

    case STATE_TRANSMITTING:
      if (stations == 0) {
        ++disconnectEvents;
        currentState = STATE_WAITING_FOR_CLIENT;
        lastStatusMs = now;
        Serial.printf("# WARN: Receiver disconnected at seq=%lu; pausing transmission...\n",
                      static_cast<unsigned long>(nextSeq));
        break;
      }

      if (nextSeq < TOTAL_PACKETS && (now - lastTxMs >= PACKET_INTERVAL_MS)) {
        lastTxMs += PACKET_INTERVAL_MS;
        // Prevent burst catch-up if paused or delayed beyond one interval.
        if (now - lastTxMs > PACKET_INTERVAL_MS) {
          lastTxMs = now;
        }

        if (sendPacket(nextSeq)) {
          ++packetsSentOk;
        } else {
          ++packetsSendFailed;
        }

        ++nextSeq;
        if (nextSeq % 100 == 0 || nextSeq == TOTAL_PACKETS) {
          Serial.printf("# Progress: %lu/%lu sent (ok=%lu, fail=%lu)\n",
                        static_cast<unsigned long>(nextSeq),
                        static_cast<unsigned long>(TOTAL_PACKETS),
                        static_cast<unsigned long>(packetsSentOk),
                        static_cast<unsigned long>(packetsSendFailed));
        }

        if (nextSeq >= TOTAL_PACKETS) {
          printFinalStats(now - txRunStartMs);
          currentState = STATE_DONE;
        }
      }
      break;

    case STATE_DONE:
      // Keep the AP alive cleanly; do not transmit duplicate bursts.
      delay(100);
      break;
  }
}
