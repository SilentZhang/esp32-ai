"""Quick serial monitor: reset the ESP32 via DTR/RTS and capture boot output.

Usage: python _serial_mon.py [COM3] [seconds]
"""
import sys, time

try:
    import serial
except ImportError:
    print("pyserial not installed — pip install pyserial", file=sys.stderr)
    sys.exit(1)

port = sys.argv[1] if len(sys.argv) > 1 else "COM3"
duration = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0

ser = serial.Serial(port, 115200, timeout=0.5)
# Reset the ESP32 via DTR/RTS toggle (same as esptool's hard reset)
ser.dtr = False
ser.rts = True
time.sleep(0.1)
ser.dtr = True
ser.rts = False
time.sleep(0.05)
ser.dtr = False

print(f"=== monitoring {port} for {duration:.0f}s (board reset) ===", flush=True)
t0 = time.time()
buf = bytearray()
while time.time() - t0 < duration:
    data = ser.read(4096)
    if data:
        buf.extend(data)
        try:
            sys.stdout.write(data.decode("utf-8", errors="replace"))
            sys.stdout.flush()
        except Exception:
            pass
    # Stop early if we see the interactive prompt and no new data for 5s
    if b">>>" in buf and not data:
        time.sleep(2)
        data = ser.read(4096)
        if not data:
            break
        buf.extend(data)
        sys.stdout.write(data.decode("utf-8", errors="replace"))
        sys.stdout.flush()

ser.close()
print("\n=== done ===", flush=True)
