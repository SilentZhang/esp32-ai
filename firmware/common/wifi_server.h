// Simple WiFi HTTP server for the ESP32-S3 PLE TinyLM sketches. Exposes a
// /generate endpoint that takes a prompt and returns the on-device LLM's
// continuation. The heavy work (BPE encode + run_generation) lives in the
// sketch via a registered callback; this header owns WiFi + HTTP only.
//
// Connection mode (adaptive):
//   * If the sketch folder contains secrets.h defining WIFI_SSID (non-empty),
//     connect to that network as a station (STA). 15s timeout, then AP fallback.
//   * Otherwise (or on STA failure) start an open AP hotspot "ESP32-TinyLM"
//     at 192.168.4.1 so the device is reachable with zero configuration. A
//     captive-portal DNS catcher makes phones pop the page automatically.
//
// Sketch contract (both esp32_llm and esp32_llm_zh follow this):
//   1. #include "../common/wifi_server.h" near the top, BEFORE emit() is
//      defined, so emit() can see wifi_capturing / wifi_capture_buf below.
//   2. In emit(): when wifi_capturing is true, append the token bytes to
//      wifi_capture_buf (one line: `if (wifi_capturing) wifi_capture_buf.concat(bytes, len);`).
//   3. Define `String handle_http_prompt(const String &prompt)` that calls
//      encode_text(prompt.c_str(), prompt.length(), ...) then sets
//      wifi_capturing=true around run_generation and returns wifi_capture_buf.
//   4. setup(): call wifi_server_begin(handle_http_prompt) after model load.
//   5. loop(): call wifi_server_loop().
//
// Single-threaded model: run_generation() is synchronous and blocks loop(),
// so serial input and HTTP requests can never run generation concurrently --
// no lock needed. delay(0) inside run_generation feeds the task WDT; the WiFi
// stack runs in its own FreeRTOS task and stays responsive during a ~20s gen.
#ifndef WIFI_SERVER_H
#define WIFI_SERVER_H
#include <WiFi.h>
#include <WebServer.h>
#include <DNSServer.h>

// ---- capture drain target --------------------------------------------------
// The sketch's emit() appends decoded token bytes here while a request is being
// served, so the full transcript (prompt echo + continuation) becomes the HTTP
// response body. Defined (not extern) because this header is included once per
// sketch translation unit.
static bool     wifi_capturing = false;
static String   wifi_capture_buf;

// ---- AP-side configuration -------------------------------------------------
static const char *WIFI_AP_SSID = "ESP32-TinyLM";
static const char *WIFI_AP_PASS = "";                          // open hotspot
static const IPAddress WIFI_AP_IP(192, 168, 4, 1);
static const IPAddress WIFI_AP_MASK(255, 255, 255, 0);

// ---- HTTP objects (constructed at static-init; begin() starts them) --------
static WebServer   wifi_http(80);
static DNSServer   wifi_dns;
static bool        wifi_ap_mode = false;

// Sketch-provided prompt handler: tokenize, run on-device generation (captured
// via wifi_capture_buf), return the generated text.
typedef String (*wifi_prompt_fn)(const String &prompt);
static wifi_prompt_fn wifi_on_prompt = nullptr;

// ---- minimal HTML form so a browser can drive the device without a client ---
static const char WIFI_INDEX_HTML[] PROGMEM =
  "<!doctype html><html><head><meta charset='utf-8'>"
  "<meta name='viewport' content='width=device-width,initial-scale=1'>"
  "<title>ESP32-S3 TinyLM</title>"
  "<style>body{font:16px/1.5 system-ui,sans-serif;max-width:680px;margin:2em auto;padding:0 1em}"
  "textarea{width:100%;box-sizing:border-box;height:96px}"
  "button{padding:.6em 1.4em;margin-top:.6em}"
  "pre{background:#f4f4f4;padding:1em;border-radius:6px;white-space:pre-wrap;word-wrap:break-word}"
  "small{color:#666}</style></head><body>"
  "<h2>ESP32-S3 PLE TinyLM</h2>"
  "<form method='POST' action='/generate'>"
  "<label>Prompt:<br><textarea name='prompt' placeholder='Once upon a time'></textarea></label>"
  "<br><button type='submit'>Generate (~20s)</button></form>"
  "<p><small>POST /generate with form field <code>prompt</code>, or GET /generate?prompt=...</small></p>"
  "</body></html>";

static void wifi_handle_root() {
  wifi_http.send(200, "text/html; charset=utf-8", String(FPSTR(WIFI_INDEX_HTML)));
}

// Run the on-device LLM for the prompt and return the continuation. Synchronous;
// ~20s for 200 tokens at ~9.5 tok/s. Web clients (browsers, curl) tolerate this.
static void wifi_handle_generate() {
  if (!wifi_on_prompt) {
    wifi_http.send(500, "text/plain; charset=utf-8", "no prompt handler registered\n");
    return;
  }
  String prompt;
  if (wifi_http.hasArg("prompt"))      prompt = wifi_http.arg("prompt");      // form field or query
  else if (wifi_http.hasArg("plain"))  prompt = wifi_http.arg("plain");      // raw body
  prompt.trim();
  if (prompt.length() == 0) {
    wifi_http.send(400, "text/plain; charset=utf-8", "missing 'prompt'\n");
    return;
  }
  String out = wifi_on_prompt(prompt);
  wifi_http.send(200, "text/plain; charset=utf-8", out);
}

static void wifi_handle_not_found() {
  // AP mode: redirect any stray URL back to the captive-portal root so phones
  // that hit a captive-detection URL land on the form.
  if (wifi_ap_mode) {
    wifi_http.sendHeader("Location", "http://192.168.4.1/");
    wifi_http.send(302, "text/plain", "");
  } else {
    wifi_http.send(404, "text/plain; charset=utf-8", "not found\n");
  }
}

// Start the AP hotspot + captive-portal DNS. Used as the zero-config default
// and as the STA fallback.
static void wifi_start_ap() {
  WiFi.mode(WIFI_AP);
  WiFi.softAPConfig(WIFI_AP_IP, WIFI_AP_IP, WIFI_AP_MASK);
  WiFi.softAP(WIFI_AP_SSID, WIFI_AP_PASS);
  // Catch all DNS lookups and resolve them to us so captive-portal detection
  // on phones redirects to the form automatically.
  wifi_dns.start(53, "*", WIFI_AP_IP);
  wifi_ap_mode = true;
  Serial.printf("WiFi: AP \"%s\" up. connect to it, open http://%s/\n",
                WIFI_AP_SSID, WiFi.softAPIP().toString().c_str());
}

// Try STA first (if secrets.h provides WIFI_SSID); fall back to AP. Then mount
// the HTTP routes. Safe to call once from setup() after the model is loaded.
static void wifi_server_begin(wifi_prompt_fn on_prompt) {
  wifi_on_prompt = on_prompt;
  WiFi.persistent(false);
  WiFi.setHostname("esp32-tinylm");

  // Optionally pull credentials from the sketch-local secrets.h. __has_include
  // keeps the build green when secrets.h is absent (AP-only mode).
#if __has_include("secrets.h")
  #include "secrets.h"
#endif
#ifndef WIFI_SSID
  #define WIFI_SSID ""
  #define WIFI_PASS ""
#endif

  bool sta_ok = false;
  if (WIFI_SSID[0] != '\0') {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.printf("WiFi: STA connecting to \"%s\".", WIFI_SSID);
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && (millis() - t0) < 15000) {
      delay(200);
      Serial.print(".");
    }
    if (WiFi.status() == WL_CONNECTED) {
      Serial.printf(" ok. IP %s\n", WiFi.localIP().toString().c_str());
      sta_ok = true;
    } else {
      Serial.println(" FAILED -> AP fallback");
    }
  }
  if (!sta_ok) wifi_start_ap();

  wifi_http.on("/",         HTTP_GET,  wifi_handle_root);
  wifi_http.on("/generate", HTTP_GET,  wifi_handle_generate);
  wifi_http.on("/generate", HTTP_POST, wifi_handle_generate);
  wifi_http.onNotFound(wifi_handle_not_found);
  wifi_http.begin();
  Serial.println("WiFi: HTTP server started");
}

// Drive the server from loop(). In AP mode also pump the captive-portal DNS.
static void wifi_server_loop() {
  if (wifi_ap_mode) wifi_dns.processNextRequest();
  wifi_http.handleClient();
}

#endif
