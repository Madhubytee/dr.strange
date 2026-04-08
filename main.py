import cv2
import mediapipe as mp
import numpy as np
import time
import math
import urllib.request
import os
from collections import deque

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

MODEL_PATH = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

NEON_GREEN = (0, 255, 70)
LINE_THICKNESS = 2
GLOW_LINE_THICKNESS = 5
LANDMARK_RADIUS = 5
GLOW_LANDMARK_RADIUS = 9
BLUR_KERNEL = (25, 25)

TRAIL_MAXLEN = 60
CIRCLE_MIN_DEGREES = 300
CIRCLE_MAX_VARIANCE_RATIO = 0.35
CIRCLE_MIN_RADIUS_PX = 30
PORTAL_FADE_DURATION = 0.5   # seconds fade-in
PORTAL_FADE_OUT      = 0.35  # seconds fade-out on clap
CLAP_THRESHOLD_PX    = 90    # palm-center distance that counts as a clap
BODY_PORTAL_FADE     = 0.4   # seconds to fade body portal in/out
BOTH_HANDS_Y_THRESH  = 0.72  # both palms must be above this fraction of frame height


# ── colour helpers ──────────────────────────────────────────────────────────

def portal_color(t_norm: float):
    """Interpolate #FF6A00 → #FFD700 (BGR)."""
    t_norm = max(0.0, min(1.0, t_norm))
    g = int(106 + (215 - 106) * t_norm)
    return (0, g, 255)


# ── geometry helpers ────────────────────────────────────────────────────────

def px(lm, w, h):
    return (int(lm.x * w), int(lm.y * h))


def palm_center_radius(landmarks, w, h):
    base = [0, 5, 9, 13, 17]
    cx = int(np.mean([landmarks[i].x for i in base]) * w)
    cy = int(np.mean([landmarks[i].y for i in base]) * h)
    wrist = px(landmarks[0], w, h)
    mid   = px(landmarks[9], w, h)
    r = int(math.hypot(mid[0] - wrist[0], mid[1] - wrist[1]) * 2.2)
    return (cx, cy), max(r, 40)


# ── hand skeleton ───────────────────────────────────────────────────────────

def draw_hand(base, glow, landmarks, w, h):
    for s, e in HAND_CONNECTIONS:
        pt1 = px(landmarks[s], w, h)
        pt2 = px(landmarks[e], w, h)
        cv2.line(glow, pt1, pt2, NEON_GREEN, GLOW_LINE_THICKNESS)
        cv2.line(base, pt1, pt2, NEON_GREEN, LINE_THICKNESS)
    for lm in landmarks:
        c = px(lm, w, h)
        cv2.circle(glow, c, GLOW_LANDMARK_RADIUS, NEON_GREEN, -1)
        cv2.circle(base, c, LANDMARK_RADIUS, NEON_GREEN, -1)


# ── circle gesture detection ────────────────────────────────────────────────

def detect_circle(trail: deque) -> bool:
    if len(trail) < 20:
        return False

    pts = np.array(trail, dtype=np.float32)
    cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    mean_r = dists.mean()

    if mean_r < CIRCLE_MIN_RADIUS_PX:
        return False
    if dists.std() / mean_r > CIRCLE_MAX_VARIANCE_RATIO:
        return False

    angles = np.degrees(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)) % 360
    sorted_a = np.sort(angles)
    gaps = np.diff(sorted_a)
    gaps = np.append(gaps, 360 - sorted_a[-1] + sorted_a[0])
    span = 360 - gaps.max()

    return span >= CIRCLE_MIN_DEGREES


# ── finger counter ──────────────────────────────────────────────────────────

def count_fingers(landmarks):
    """Return number of extended fingers (0-5)."""
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    count = sum(landmarks[t].y < landmarks[p].y for t, p in zip(tips, pips))

    # Thumb: tip farther from wrist than MCP joint → extended
    t_tip  = np.array([landmarks[4].x, landmarks[4].y])
    t_mcp  = np.array([landmarks[2].x, landmarks[2].y])
    wrist  = np.array([landmarks[0].x, landmarks[0].y])
    if np.linalg.norm(t_tip - wrist) > np.linalg.norm(t_mcp - wrist) * 1.3:
        count += 1

    return count


# ── trail drawing ────────────────────────────────────────────────────────────

def draw_trail(canvas, trail: deque):
    pts = list(trail)
    n = len(pts)
    if n < 2:
        return canvas
    for i in range(1, n):
        frac = i / n
        alpha = frac * 0.85
        color = portal_color(frac)
        thick = max(1, int(3 * frac))
        # blend trail onto canvas
        pt1, pt2 = pts[i - 1], pts[i]
        overlay = canvas.copy()
        cv2.line(overlay, pt1, pt2, color, thick + 2)
        cv2.addWeighted(overlay, alpha * 0.5, canvas, 1 - alpha * 0.5, 0, canvas)
        cv2.line(canvas, pt1, pt2, color, thick)
    return canvas


# ── portal / mandala ─────────────────────────────────────────────────────────

def draw_mandala(canvas, center, radius, t, alpha):
    if alpha <= 0.01:
        return canvas

    layer = np.zeros_like(canvas)

    # concentric broken rings — even rings clockwise, odd counter-clockwise
    ring_cfg = [
        # (radius_frac, n_arcs, arc_fill_frac, thickness, speed_mult)
        (1.00, 8,  0.55, 3, 1.0),
        (0.82, 10, 0.50, 2, 1.3),
        (0.65, 12, 0.50, 2, 1.6),
        (0.50, 10, 0.55, 2, 1.9),
        (0.36, 8,  0.60, 2, 2.2),
        (0.22, 6,  0.65, 2, 2.6),
        (0.10, 4,  0.70, 1, 3.0),
    ]
    for idx, (r_frac, n_arcs, fill, thick, spd) in enumerate(ring_cfg):
        r = int(radius * r_frac)
        if r < 4:
            continue
        direction = 1 if idx % 2 == 0 else -1
        offset = t * spd * direction
        arc_span = int(360 * fill / n_arcs)
        color = portal_color(idx / (len(ring_cfg) - 1))
        for j in range(n_arcs):
            start = int(math.degrees(offset + j * 2 * math.pi / n_arcs)) % 360
            cv2.ellipse(layer, center, (r, r), 0, start, start + arc_span, color, thick)

    # radial spokes (rotate slowly with outermost ring)
    n_spokes = 16
    spoke_angle_base = t * 1.0
    for i in range(n_spokes):
        angle = spoke_angle_base + i * 2 * math.pi / n_spokes
        r1 = int(radius * 0.06)
        r2 = int(radius * 0.38)
        x1 = int(center[0] + r1 * math.cos(angle))
        y1 = int(center[1] + r1 * math.sin(angle))
        x2 = int(center[0] + r2 * math.cos(angle))
        y2 = int(center[1] + r2 * math.sin(angle))
        cv2.line(layer, (x1, y1), (x2, y2), portal_color(0.4), 1)

    # orbiting sparks (counter-rotate against outermost ring)
    n_sparks = 24
    for i in range(n_sparks):
        angle = -t * 2.8 + i * 2 * math.pi / n_sparks
        wobble = radius * (0.88 + 0.12 * math.sin(t * 4 + i * 1.5))
        sx = int(center[0] + wobble * math.cos(angle))
        sy = int(center[1] + wobble * math.sin(angle))
        size = 2 + int(2 * abs(math.sin(t * 3 + i)))
        cv2.circle(layer, (sx, sy), size, portal_color(1.0), -1)

    # glowing core
    cv2.circle(layer, center, int(radius * 0.07), portal_color(1.0), -1)
    cv2.circle(layer, center, int(radius * 0.04), (200, 240, 255), -1)

    # composite: glow pass first, then sharp layer on top, both scaled by alpha
    blurred = cv2.GaussianBlur(layer, (35, 35), 0)
    glow_combined = cv2.add(blurred, layer)
    canvas = cv2.addWeighted(canvas, 1.0, glow_combined, alpha, 0)
    return canvas


# ── body portal ─────────────────────────────────────────────────────────────

def draw_body_portal(canvas, center, radius, t, alpha):
    """Large spinning portal ring meant to encircle the user's body."""
    if alpha <= 0.01:
        return canvas

    layer = np.zeros_like(canvas)
    cx, cy = center

    # outer glow halo
    cv2.circle(layer, center, radius, portal_color(0.0), 18)

    # three concentric rings: outer CW, mid CCW, inner CW
    ring_cfg = [
        (1.00, 10, 0.50, 5,  1.0),
        (0.88,  8, 0.55, 3, -1.4),
        (0.76, 12, 0.45, 2,  1.9),
        (0.64,  8, 0.55, 2, -2.3),
    ]
    for idx, (r_frac, n_arcs, fill, thick, spd) in enumerate(ring_cfg):
        r = int(radius * r_frac)
        direction = 1 if idx % 2 == 0 else -1
        offset = t * spd * direction
        arc_span = int(360 * fill / n_arcs)
        color = portal_color(idx / (len(ring_cfg) - 1))
        for j in range(n_arcs):
            start = int(math.degrees(offset + j * 2 * math.pi / n_arcs)) % 360
            cv2.ellipse(layer, center, (r, r), 0, start, start + arc_span, color, thick)

    # dense orbiting sparks along the outermost ring
    n_sparks = 48
    for i in range(n_sparks):
        angle = t * 1.8 + i * 2 * math.pi / n_sparks
        wobble = radius * (0.97 + 0.04 * math.sin(t * 5 + i * 1.7))
        sx = int(cx + wobble * math.cos(angle))
        sy = int(cy + wobble * math.sin(angle))
        size = 2 + int(3 * abs(math.sin(t * 2.5 + i)))
        cv2.circle(layer, (sx, sy), size, portal_color(1.0), -1)

    # radial energy streaks shooting inward from the ring
    n_streaks = 24
    for i in range(n_streaks):
        angle = -t * 0.9 + i * 2 * math.pi / n_streaks
        r_out = int(radius * 0.98)
        r_in  = int(radius * 0.72)
        x1 = int(cx + r_out * math.cos(angle))
        y1 = int(cy + r_out * math.sin(angle))
        x2 = int(cx + r_in  * math.cos(angle))
        y2 = int(cy + r_in  * math.sin(angle))
        cv2.line(layer, (x1, y1), (x2, y2), portal_color(0.6), 1)

    blurred = cv2.GaussianBlur(layer, (45, 45), 0)
    combined = cv2.add(cv2.addWeighted(blurred, 1.8, layer, 1.0, 0), layer)
    canvas = cv2.addWeighted(canvas, 1.0, combined, alpha, 0)
    return canvas


# ── model download ───────────────────────────────────────────────────────────

def download_model():
    if not os.path.exists(MODEL_PATH):
        print("Downloading hand landmark model (~8 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model ready.")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    download_model()

    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    BaseOptions           = mp.tasks.BaseOptions
    HandLandmarker        = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode     = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.7,
        min_tracking_confidence=0.5,
    )

    trail: deque = deque(maxlen=TRAIL_MAXLEN)
    portal_alpha  = 0.0
    portal_active = False
    portal_closing = False
    clap_hands_close = False
    body_portal_alpha   = 0.0   # body-encircling portal
    body_portal_closing = False
    prev_time  = time.time()
    start_time = time.time()

    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            t = time.time() - start_time

            canvas     = frame.copy()
            glow_layer = np.zeros((h, w, 3), dtype=np.uint8)

            rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result   = landmarker.detect_for_video(mp_image, int(time.time() * 1000))

            right_hand_data = None   # (center, radius) for hand portal
            left_tip        = None   # (x, y) index fingertip
            all_palm_centers = []    # collect both palm centers for body portal

            for hand_landmarks, handedness in zip(
                result.hand_landmarks, result.handedness
            ):
                # After horizontal flip: MediaPipe "Left" label = user's right hand
                label    = handedness[0].category_name
                is_right = (label == "Left")   # swap due to mirror flip

                draw_hand(canvas, glow_layer, hand_landmarks, w, h)

                center, radius = palm_center_radius(hand_landmarks, w, h)
                fingers = count_fingers(hand_landmarks)
                all_palm_centers.append((center, hand_landmarks, fingers))

                if is_right:
                    right_hand_data = (center, radius)
                else:
                    left_tip = px(hand_landmarks[8], w, h)

            # ── left hand: collect trail & detect circle ──
            if left_tip is not None:
                trail.append(left_tip)
                canvas = draw_trail(canvas, trail)

                if not portal_active and detect_circle(trail):
                    portal_active = True
                    portal_alpha  = 0.0
                    trail.clear()
            else:
                # slowly fade trail when hand leaves
                if trail:
                    trail.popleft()

            curr_time = time.time()
            dt = curr_time - prev_time

            # ── clap detection ──
            if right_hand_data and left_tip is not None:
                left_center = left_tip  # close enough for clap check
                dist = math.hypot(right_hand_data[0][0] - left_center[0],
                                  right_hand_data[0][1] - left_center[1])
                hands_now_close = dist < CLAP_THRESHOLD_PX
                if hands_now_close and not clap_hands_close:
                    if portal_active:
                        portal_closing = True
                    if body_portal_alpha > 0.01:
                        body_portal_closing = True
                clap_hands_close = hands_now_close
            else:
                clap_hands_close = False

            # ── fade in / fade out ──
            if portal_closing:
                portal_alpha = max(0.0, portal_alpha - dt / PORTAL_FADE_OUT)
                if portal_alpha <= 0.0:
                    portal_active  = False
                    portal_closing = False
                    trail.clear()
            elif portal_active and portal_alpha < 1.0:
                portal_alpha = min(1.0, portal_alpha + dt / PORTAL_FADE_DURATION)

            # ── body portal: one hand high-five (5), other four fingers (4) ──
            both_raised = False
            if len(all_palm_centers) == 2 and not body_portal_closing:
                counts = {all_palm_centers[0][2], all_palm_centers[1][2]}
                both_raised = (4 in counts and 5 in counts)
            if both_raised:
                body_portal_alpha = min(1.0, body_portal_alpha + dt / BODY_PORTAL_FADE)
            else:
                body_portal_alpha = max(0.0, body_portal_alpha - dt / BODY_PORTAL_FADE)
                if body_portal_alpha <= 0.0:
                    body_portal_closing = False

            if body_portal_alpha > 0.01:
                if len(all_palm_centers) == 2:
                    c1, c2 = all_palm_centers[0][0], all_palm_centers[1][0]  # center only
                    body_cx = (c1[0] + c2[0]) // 2
                    body_cy = (c1[1] + c2[1]) // 2
                    body_r  = max(int(math.hypot(c1[0]-c2[0], c1[1]-c2[1]) * 0.62),
                                  int(min(w, h) * 0.28))
                else:
                    body_cx, body_cy, body_r = w // 2, h // 2, int(min(w, h) * 0.4)
                canvas = draw_body_portal(canvas, (body_cx, body_cy), body_r, t, body_portal_alpha)

            # ── draw portal on right hand ──
            if right_hand_data and portal_alpha > 0.01:
                center, radius = right_hand_data
                canvas = draw_mandala(canvas, center, radius, t, portal_alpha)

            # ── hand skeleton glow ──
            blurred_glow = cv2.GaussianBlur(glow_layer, BLUR_KERNEL, 0)
            canvas = cv2.add(canvas, blurred_glow)

            # ── FPS ──
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            cv2.putText(canvas, f"FPS: {int(fps)}", (10, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, NEON_GREEN, 2, cv2.LINE_AA)

            # ── hint ──
            if body_portal_alpha > 0.01 or body_portal_closing:
                pass  # body portal active, no hint needed
            elif not portal_active and not portal_closing:
                cv2.putText(canvas, "Circle=portal  |  High-five + 4 fingers=body portal",
                            (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.48, (0, 140, 255), 1, cv2.LINE_AA)
            elif portal_active and not portal_closing:
                cv2.putText(canvas, "Clap to close the portal",
                            (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (0, 140, 255), 1, cv2.LINE_AA)

            cv2.imshow("Anti-Gravity | Dr. Strange Portal", canvas)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
