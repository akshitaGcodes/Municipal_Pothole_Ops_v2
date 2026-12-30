from pathlib import Path
from ultralytics import YOLO
import cv2
import random
import time

# --- Paths (relative to project root) ---
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "best.pt"
SOURCE = str(ROOT / "videos" / "test_road_video1.mp4")  # or "0" for webcam
OUT_VIDEO = ROOT / "pothole_output.mp4"
REPORT_FILE = ROOT / "municipal_report.txt"

# --- Camera / Flight Parameters ---
SENSOR_WIDTH_MM = 7.68
FOCAL_LENGTH_MM = 2.1
ALTITUDE_M = 5.0          
CONF_THRESHOLD = 0.38    

def get_simulated_gps():
    base_lat, base_lon = 28.5190, 77.3659
    return (
        base_lat + random.uniform(-0.0005, 0.0005),
        base_lon + random.uniform(-0.0005, 0.0005),
    )

def put_label(frame, text, x, y, font_scale=0.55, thickness=1,
              text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    y = max(y, th + baseline + 2)  
    cv2.rectangle(
        frame,
        (x - 2, y - th - baseline - 2),
        (x + tw + 2, y + baseline),
        bg_color,
        cv2.FILLED,
    )
    cv2.putText(frame, text, (x, y), font, font_scale,
                text_color, thickness, cv2.LINE_AA)

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))

    src = int(SOURCE) if SOURCE.isdigit() else SOURCE
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {SOURCE}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Dynamic GSD using the actual video width (cm per pixel)
    gsd = (ALTITUDE_M * SENSOR_WIDTH_MM) / (FOCAL_LENGTH_MM * width) * 100

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUT_VIDEO), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output writer: {OUT_VIDEO}")

    logged_ids = set()
    high_count = 0
    moderate_count = 0
    session_start = time.strftime("%Y-%m-%d %H:%M:%S")

    print("Processing video... (press Q to quit live preview)")

    with open(REPORT_FILE, "w", encoding="utf-8") as report_f:
        report_f.write(f"=== POTHOLE DETECTION SESSION {session_start} ===\n")
        report_f.write(f"Video: {SOURCE} ({width}x{height} @ {fps:.1f} FPS)\n")
        report_f.write(f"GSD: {gsd:.4f} cm/px | Altitude: {ALTITUDE_M} m\n\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.track(
                source=frame,
                conf=CONF_THRESHOLD,
                persist=True,
                verbose=False,
            )

            for result in results:
                if result.boxes is None or len(result.boxes) == 0:
                    continue

                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    _, _, bw, bh = box.xywh[0].tolist()
                    conf = float(box.conf[0].item())
                    track_id = int(box.id[0].item()) if box.id is not None else -1

                    real_w = bw * gsd
                    real_h = bh * gsd
                    severity = "HIGH" if real_w > 30 else "MODERATE"
                    box_color = (0, 0, 255) if severity == "HIGH" else (0, 165, 255)

                    label_id = f"PH-{track_id}" if track_id != -1 else "PH"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    put_label(
                        frame,
                        f"{label_id} {conf * 100:.0f}%",
                        x1, y1 - 4,
                        font_scale=0.55, thickness=2,
                        text_color=(255, 255, 255), bg_color=box_color,
                    )
                    put_label(
                        frame,
                        f"{real_w:.0f}cm x {real_h:.0f}cm [{severity}]",
                        x1, y2 + 18,
                        font_scale=0.48, thickness=1,
                        text_color=(0, 255, 255), bg_color=(30, 30, 30),
                    )

                    # Log each unique tracked pothole once
                    if track_id != -1 and track_id not in logged_ids:
                        logged_ids.add(track_id)
                        if severity == "HIGH":
                            high_count += 1
                        else:
                            moderate_count += 1
                        lat, lon = get_simulated_gps()
                        ts = time.strftime("%H:%M:%S")
                        report_f.write(
                            f"--- {label_id} ---\n"
                            f"  Timestamp  : {ts}\n"
                            f"  Confidence : {conf * 100:.1f}%\n"
                            f"  Location   : SIMULATED ({lat:.6f}, {lon:.6f})\n"
                            f"  Size       : {real_w:.1f} cm x {real_h:.1f} cm\n"
                            f"  Severity   : {severity}\n\n"
                        )

            writer.write(frame)
            cv2.imshow("Pothole Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        total = len(logged_ids)
        report_f.write(
            f"=== SESSION END ===\n"
            f"Total Unique Potholes: {total} | HIGH: {high_count} | MODERATE: {moderate_count}\n"
        )

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print(f"\nDone! {len(logged_ids)} unique pothole(s) logged "
          f"({high_count} HIGH, {moderate_count} MODERATE).")
    print(f"Output video : {OUT_VIDEO}")
    print(f"Report file  : {REPORT_FILE}")

if __name__ == "__main__":
    main()