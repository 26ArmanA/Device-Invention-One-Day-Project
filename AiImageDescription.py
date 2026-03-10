import cv2
from gpiozero import LED
import time
from picamera2 import Picamera2
from ultralytics import YOLO
import numpy as np
import base64
import threading
from groq import Groq
from ultralytics import YOLO
#Written with heavy help from Claude

# Download and export to ONNX if the file doesn't exist
import os
if not os.path.exists("yolo11n-pose.onnx"):
    print("Exporting YOLO pose model to ONNX...")
    tmp = YOLO("yolo11n-pose.pt")   # downloads the .pt from Ultralytics automatically
    tmp.export(format="onnx")
    print("Export done!")

model = YOLO("yolo11n-pose.onnx", task='pose')

# ── Models & Hardware ────────────────────────────────────────────────────────
model = YOLO("yolo11n-pose.onnx", task='pose')
led   = LED(18)

# Replace with your actual Groq API key (or set env var GROQ_API_KEY)
groq_client = Groq(api_key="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")

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"size": (640, 640)}))
picam2.start()
print("Camera ready! Press 'q' to quit")

# ── Jumping Jack State ────────────────────────────────────────────────────────
jack_state      = "closed"
jack_count      = 0
led_active_until = 0

# ── Groq Vision State ─────────────────────────────────────────────────────────
groq_description     = "Waiting for AI description..."
groq_last_called     = 0
GROQ_INTERVAL        = 5          # seconds between Groq calls
groq_lock            = threading.Lock()
groq_busy            = False      # prevents overlapping requests


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_keypoint(keypoints, idx, conf_threshold=0.4):
    if keypoints is None or len(keypoints) <= idx:
        return None
    kp = keypoints[idx]
    if len(kp) >= 3 and kp[2] < conf_threshold:
        return None
    return (kp[0], kp[1])


def is_jumping_jack_open(kps):
    pts = {i: get_keypoint(kps, i) for i in [5, 6, 9, 10, 11, 12, 15, 16]}
    if any(v is None for v in pts.values()):
        return False
    arms_up    = pts[9][1] < pts[5][1] and pts[10][1] < pts[6][1]
    legs_spread = abs(pts[16][0] - pts[15][0]) > abs(pts[12][0] - pts[11][0]) * 1.5
    return arms_up and legs_spread


def is_jumping_jack_closed(kps):
    pts = {i: get_keypoint(kps, i) for i in [5, 6, 9, 10, 11, 12, 15, 16]}
    if any(v is None for v in pts.values()):
        return False
    arms_down   = pts[9][1] > pts[5][1] and pts[10][1] > pts[6][1]
    legs_closed = abs(pts[16][0] - pts[15][0]) <= abs(pts[12][0] - pts[11][0]) * 1.2
    return arms_down and legs_closed


def frame_to_base64(frame):
    """Encode a BGR OpenCV frame as a JPEG base64 string."""
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return base64.b64encode(buffer).decode('utf-8')


def call_groq_vision(frame):
    """Send frame to Groq vision model in a background thread."""
    global groq_description, groq_busy

    try:
        b64 = frame_to_base64(frame)
        response = groq_client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",  # Groq vision model
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}"
                            }
                        },
                        {
                            "type": "text",
                            "text": (
                                "You are observing a live camera feed. "
                                "Briefly describe what you see in 1-2 sentences. "
                                "Focus on people, their actions, and anything notable."
                            )
                        }
                    ]
                }
            ],
            max_tokens=100,
        )
        desc = response.choices[0].message.content.strip()
        with groq_lock:
            groq_description = desc
        print(f"[Groq] {desc}")

    except Exception as e:
        with groq_lock:
            groq_description = f"Groq error: {e}"
        print(f"[Groq ERROR] {e}")

    finally:
        groq_busy = False


def maybe_call_groq(frame):
    """Trigger a Groq vision call if enough time has passed and no call is in flight."""
    global groq_last_called, groq_busy
    now = time.time()
    if groq_busy or (now - groq_last_called) < GROQ_INTERVAL:
        return
    groq_busy        = True
    groq_last_called = now
    # Run in background so it never blocks the video loop
    t = threading.Thread(target=call_groq_vision, args=(frame.copy(),), daemon=True)
    t.start()


def draw_wrapped_text(img, text, x, y, max_width, font_scale=0.55, color=(255, 255, 255), thickness=1):
    """Draw text that wraps at max_width pixels."""
    words  = text.split()
    lines  = []
    line   = ""
    for word in words:
        test = f"{line} {word}".strip()
        (w, _), _ = cv2.getTextSize(test, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        if w > max_width and line:
            lines.append(line)
            line = word
        else:
            line = test
    if line:
        lines.append(line)

    line_h = int(cv2.getTextSize("A", cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][1] * 2.2)
    for i, l in enumerate(lines):
        cv2.putText(img, l, (x, y + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness + 2)   # shadow
        cv2.putText(img, l, (x, y + i * line_h),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)


# ── Main Loop ─────────────────────────────────────────────────────────────────
frame_count    = 0
last_annotated = None

while True:
    frame = picam2.capture_array()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Trigger async Groq call (non-blocking)
    maybe_call_groq(frame)

    if frame_count % 2 == 0:
        results        = model(frame, imgsz=640, conf=0.5, verbose=False)
        last_annotated = results[0].plot()

        # ── Jumping-jack detection ────────────────────────────────────────────
        for person in results[0].keypoints:
            kps = person.data[0].cpu().numpy()

            if jack_state == "closed" and is_jumping_jack_open(kps):
                jack_state = "open"
            elif jack_state == "open" and is_jumping_jack_closed(kps):
                jack_state       = "closed"
                jack_count      += 1
                led_active_until = time.time() + 0.5
                print(f"Jumping jack #{jack_count} detected!")

        # LED control
        if time.time() < led_active_until:
            led.on()
        else:
            led.off()

        # ── Overlay: FPS + jack count ─────────────────────────────────────────
        fps = 1000 / results[0].speed['inference']
        cv2.putText(last_annotated, f'FPS: {fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(last_annotated, f'Jumping Jacks: {jack_count}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # ── Overlay: Groq description bar ────────────────────────────────────
        h, w = last_annotated.shape[:2]
        bar_h = 160
        overlay = last_annotated.copy()
        cv2.rectangle(overlay, (0, h - bar_h), (w, h), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, last_annotated, 0.4, 0, last_annotated)

        with groq_lock:
            desc_snapshot = groq_description
        draw_wrapped_text(last_annotated, f"AI: {desc_snapshot}",
                          x=8, y=h - bar_h + 18, max_width=w - 16)

    display = last_annotated if last_annotated is not None else frame
    cv2.imshow('Pose Detection + Groq Vision', display)

    frame_count += 1
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

picam2.stop()
cv2.destroyAllWindows()
