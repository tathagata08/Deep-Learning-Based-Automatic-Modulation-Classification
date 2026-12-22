/**
 * AMC Phase 1 — ESP32 #2 Receiver Firmware
 *
 * Role:
 *   - Connects to ESP32 #1 Wi-Fi Access Point (AMC_TRANSMITTER).
 *   - Uses static IP 192.168.4.2 (gateway 192.168.4.1, subnet 255.255.255.0).
 *   - Listens for UDP packets on port 4210.
 *   - Performs basic AMC1 packet structure validation without modifying payload,
 *     sequence number, or checksum.
 *   - Forwards valid-structure packets verbatim over USB serial at 115200 baud.
 *   - Does not fabricate missing packets.
 *   - Prefixes all diagnostic messages with '#' so Python can ignore them.
 */

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>

// ---------------------------------------------------------------------------
// Fixed Network & Serial Configuration (Phase 1)
// ---------------------------------------------------------------------------
static const char *WIFI_SSID = "AMC_TRANSMITTER";
static const char *WIFI_PASSWORD = "amc12345";

static const IPAddress RECEIVER_IP(192, 168, 4, 2);
static const IPAddress GATEWAY_IP(192, 168, 4, 1);
static const IPAddress SUBNET_MASK(255, 255, 255, 0);

static const uint16_t UDP_PORT = 4210;
static const uint32_t SERIAL_BAUD = 115200;

static const size_t PAYLOAD_HEX_LEN = 64;
static const size_t RX_BUFFER_SIZE = 128;

static const unsigned long WIFI_RETRY_INTERVAL_MS = 5000;
static const unsigned long IDLE_SUMMARY_DELAY_MS = 5000;
static const unsigned long DISCONNECTED_LOG_INTERVAL_MS = 5000;

// ---------------------------------------------------------------------------
// State & Counters
// ---------------------------------------------------------------------------
WiFiUDP udp;

bool wifiConnected = false;
bool udpListening = false;

unsigned long lastWifiAttemptMs = 0;
unsigned long lastDisconnectedLogMs = 0;
unsigned long lastPacketRxMs = 0;
bool summaryPrintedForBurst = true;

uint32_t forwardedCount = 0;
uint32_t malformedCount = 0;
uint32_t oversizedCount = 0;

// ---------------------------------------------------------------------------
// Helper Functions
// ---------------------------------------------------------------------------
static bool isAsciiDigit(char c) {
  return (c >= '0' && c <= '9');
}

static bool isAsciiHex(char c) {
  return (c >= '0' && c <= '9') ||
         (c >= 'A' && c <= 'F') ||
         (c >= 'a' && c <= 'f');
}

/**
 * Validates basic AMC1 packet structure WITHOUT modifying the input string:
 *   AMC1,<digits>,<64 hex chars>,<digits 0..65535>
 *
 * Checksum accuracy and payload determinism are intentionally NOT enforced
 * here so the Python script can independently verify and report corrupted
 * packets with their original fields intact.
 */
static bool validatePacketStructure(const char *packet) {
  if (packet == nullptr) {
    return false;
  }

  // Field 0: exact protocol tag "AMC1,"
  if (strncmp(packet, "AMC1,", 5) != 0) {
    return false;
  }

  // Field 1: sequence number (1+ ASCII digits) followed by ','
  const char *p = packet + 5;
  const char *seqStart = p;
  while (isAsciiDigit(*p)) {
    ++p;
  }
  if (p == seqStart || *p != ',') {
    return false;
  }
  ++p; // Skip ','

  // Field 2: payload_hex (exactly 64 hex characters) followed by ','
  const char *hexStart = p;
  for (size_t i = 0; i < PAYLOAD_HEX_LEN; ++i) {
    if (!isAsciiHex(*p)) {
      return false;
    }
    ++p;
  }
  if (static_cast<size_t>(p - hexStart) != PAYLOAD_HEX_LEN || *p != ',') {
    return false;
  }
  ++p; // Skip ','

  // Field 3: checksum (1+ ASCII digits, range 0..65535) until end of string
  const char *chkStart = p;
  uint32_t chkValue = 0;
  while (isAsciiDigit(*p)) {
    chkValue = chkValue * 10U + static_cast<uint32_t>(*p - '0');
    if (chkValue > 65535U) {
      return false;
    }
    ++p;
  }
  if (p == chkStart || *p != '\0') {
    return false;
  }

  return true;
}

static void drainCurrentUdpPacket() {
  uint8_t discard[64];
  while (udp.available() > 0) {
    int n = udp.read(discard, sizeof(discard));
    if (n <= 0) {
      break;
    }
  }
}

static void initiateWifiConnection() {
  WiFi.disconnect(false);
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.setSleep(false);

  if (!WiFi.config(RECEIVER_IP, GATEWAY_IP, SUBNET_MASK)) {
    Serial.println("# WARN: Failed to apply static IP configuration");
  }

  Serial.printf("# Connecting to Wi-Fi SSID '%s'...\n", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  lastWifiAttemptMs = millis();
}

static void handleWifiState(unsigned long now) {
  wl_status_t status = WiFi.status();

  if (status == WL_CONNECTED) {
    if (!wifiConnected) {
      wifiConnected = true;
      IPAddress localIp = WiFi.localIP();
      Serial.println("# Wi-Fi connected");
      Serial.printf("# Local IP   : %s\n", localIp.toString().c_str());
      Serial.printf("# Gateway IP : %s\n", WiFi.gatewayIP().toString().c_str());
      Serial.printf("# RSSI       : %ld dBm\n", static_cast<long>(WiFi.RSSI()));

      if (localIp != RECEIVER_IP) {
        Serial.printf("# WARN: Expected static IP %s but got %s\n",
                      RECEIVER_IP.toString().c_str(),
                      localIp.toString().c_str());
      }
    }

    if (!udpListening) {
      if (udp.begin(UDP_PORT) == 1) {
        udpListening = true;
        Serial.printf("# Listening for UDP packets on port %u\n",
                      static_cast<unsigned>(UDP_PORT));
      } else {
        Serial.printf("# ERROR: udp.begin(%u) failed; will retry\n",
                      static_cast<unsigned>(UDP_PORT));
      }
    }
  } else {
    if (wifiConnected) {
      wifiConnected = false;
      Serial.printf("# WARN: Wi-Fi disconnected (status=%d); waiting to reconnect...\n",
                    static_cast<int>(status));
    }

    if (udpListening) {
      udp.stop();
      udpListening = false;
      Serial.println("# UDP listener stopped until Wi-Fi reconnects");
    }

    if (now - lastWifiAttemptMs >= WIFI_RETRY_INTERVAL_MS) {
      lastWifiAttemptMs = now;
      WiFi.reconnect();
    }

    if (now - lastDisconnectedLogMs >= DISCONNECTED_LOG_INTERVAL_MS) {
      lastDisconnectedLogMs = now;
      Serial.printf("# Waiting for Wi-Fi '%s' (status=%d)...\n",
                    WIFI_SSID,
                    static_cast<int>(status));
    }
  }
}

static void processIncomingUdpPackets(unsigned long now) {
  char rxBuf[RX_BUFFER_SIZE];
  int packetSize;

  // Drain all queued UDP packets immediately with zero artificial delays.
  while ((packetSize = udp.parsePacket()) > 0) {
    if (packetSize >= static_cast<int>(sizeof(rxBuf))) {
      ++oversizedCount;
      drainCurrentUdpPacket();
      Serial.printf("# WARN: Dropped oversized UDP packet (size=%d)\n", packetSize);
      continue;
    }

    int bytesRead = udp.read(reinterpret_cast<uint8_t *>(rxBuf), sizeof(rxBuf) - 1);
    if (bytesRead <= 0) {
      continue;
    }
    rxBuf[bytesRead] = '\0';

    // Trim trailing CR/LF characters if present.
    while (bytesRead > 0 &&
           (rxBuf[bytesRead - 1] == '\n' || rxBuf[bytesRead - 1] == '\r')) {
      rxBuf[--bytesRead] = '\0';
    }

    // Drain any stray bytes belonging to the same datagram.
    if (udp.available() > 0) {
      drainCurrentUdpPacket();
    }

    if (!validatePacketStructure(rxBuf)) {
      ++malformedCount;
      Serial.printf("# WARN: Dropped malformed packet (len=%d)\n", bytesRead);
      continue;
    }

    // Forward verbatim to laptop over USB serial.
    Serial.println(rxBuf);
    ++forwardedCount;
    lastPacketRxMs = now;
    summaryPrintedForBurst = false;
  }
}

// ---------------------------------------------------------------------------
// Arduino Lifecycle
// ---------------------------------------------------------------------------
void setup() {
  Serial.begin(SERIAL_BAUD);
  delay(300);

  Serial.println();
  Serial.println("# AMC Phase 1 — ESP32 #2 Receiver Booting");
  Serial.printf("# Serial baud: %lu\n", static_cast<unsigned long>(SERIAL_BAUD));
  initiateWifiConnection();
  lastDisconnectedLogMs = millis();
}

void loop() {
  unsigned long now = millis();
  handleWifiState(now);

  if (udpListening) {
    processIncomingUdpPackets(now);

    // Emit a quiet diagnostic summary only after reception has been idle.
    if (!summaryPrintedForBurst &&
        forwardedCount > 0 &&
        (now - lastPacketRxMs >= IDLE_SUMMARY_DELAY_MS)) {
      summaryPrintedForBurst = true;
      Serial.printf("# RX STATUS: forwarded=%lu, malformed=%lu, oversized=%lu, RSSI=%ld dBm\n",
                    static_cast<unsigned long>(forwardedCount),
                    static_cast<unsigned long>(malformedCount),
                    static_cast<unsigned long>(oversizedCount),
                    static_cast<long>(WiFi.RSSI()));
    }
  } else {
    // Brief yield only when offline to keep the CPU idle until Wi-Fi is up.
    delay(20);
  }
}
