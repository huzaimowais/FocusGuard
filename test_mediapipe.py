import argparse
import os
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from ultralytics import YOLO
from focus_scorer import FocusScorer
from focus_db import FocusDatabase


MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"


def calculate_distance(p1: tuple, p2: tuple) -> float:
    """Calculate Euclidean distance between two points."""
    return np.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def calculate_ear(eye_landmarks: list) -> float:
    """
    Calculate Eye Aspect Ratio (EAR).
    Eye landmarks: [p1, p2, p3, p4, p5, p6]
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    p1, p2, p3, p4, p5, p6 = eye_landmarks
    numerator = calculate_distance(p2, p6) + calculate_distance(p3, p5)
    denominator = 2.0 * calculate_distance(p1, p4)
    if denominator == 0:
        return 0
    return numerator / denominator


def get_face_landmarks(results) -> object | None:
    """Return the first detected face landmarks, or None when no face is visible."""
    if not results or not getattr(results, "face_landmarks", None):
        return None
    return results.face_landmarks[0]


def get_head_pose(face_landmarks) -> tuple:
    """Estimate a stable head-pose proxy from facial landmarks.

    The previous implementation used raw arctan2 on landmark differences, which
    produced large values for a neutral face. This version uses normalized
    landmark ratios so a centered face stays near 0 and only clear deviations
    trigger "looking away".
    """
    if face_landmarks is None:
        return 0.0, 0.0, 0.0

    nose = np.array([face_landmarks[1].x, face_landmarks[1].y])
    left_eye = np.array([face_landmarks[33].x, face_landmarks[33].y])
    right_eye = np.array([face_landmarks[263].x, face_landmarks[263].y])
    left_mouth = np.array([face_landmarks[61].x, face_landmarks[61].y])
    right_mouth = np.array([face_landmarks[291].x, face_landmarks[291].y])

    eye_center = (left_eye + right_eye) / 2
    mouth_center = (left_mouth + right_mouth) / 2

    eye_distance = max(np.linalg.norm(right_eye - left_eye), 1e-6)
    face_height = max(np.linalg.norm(mouth_center - eye_center), 1e-6)

    # These values are proxy angles, not calibrated anatomical angles.
    yaw_degrees = np.degrees(np.arctan2((nose[0] - eye_center[0]), eye_distance))
    pitch_degrees = np.degrees(np.arctan2((nose[1] - eye_center[1]), face_height))

    eye_vector = right_eye - left_eye
    mouth_vector = right_mouth - left_mouth
    roll_degrees = np.degrees(np.arctan2(eye_vector[1], eye_vector[0]))

    return pitch_degrees, yaw_degrees, roll_degrees


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test MediaPipe for head pose and eye state")
    parser.add_argument("--source", type=int, default=0, help="Camera index")
    parser.add_argument("--model-asset", type=str, default="face_landmarker.task", help="Path to MediaPipe FaceLandmarker model file")
    parser.add_argument("--phone-model", type=str, default="yolov8n.pt", help="Path to YOLO model for phone detection")
    parser.add_argument("--phone-confidence", type=float, default=0.25, help="Confidence threshold for phone detection")
    parser.add_argument(
        "--camera-backend",
        type=str,
        default="auto",
        choices=["auto", "dshow", "msmf", "any"],
        help="OpenCV capture backend to try",
    )
    parser.add_argument(
        "--scan-sources",
        action="store_true",
        help="Try nearby camera indices if the requested source does not work",
    )
    parser.add_argument("--ear-threshold", type=float, default=0.2, help="EAR threshold for drowsiness")
    parser.add_argument("--yaw-threshold", type=float, default=30, help="Yaw angle threshold for looking away")
    parser.add_argument("--pitch-threshold", type=float, default=20, help="Pitch angle threshold for head down")
    parser.add_argument("--db-path", type=str, default="focus_monitor.db", help="SQLite database path")
    parser.add_argument("--disable-db", action="store_true", help="Disable session/event logging to SQLite")
    parser.add_argument("--score-debug", action="store_true", help="Show raw scorer inputs on screen")
    return parser.parse_args()


def ensure_model_asset(model_asset_path: str) -> str:
    """Download the FaceLandmarker model if it is not already present."""
    if os.path.exists(model_asset_path):
        return model_asset_path

    print(f"Model asset not found at '{model_asset_path}'. Downloading from MediaPipe model zoo...")
    urllib.request.urlretrieve(MODEL_URL, model_asset_path)
    print(f"Downloaded model asset to '{model_asset_path}'.")
    return model_asset_path


def backend_candidates(backend_name: str) -> list[int]:
    if backend_name == "dshow":
        return [cv2.CAP_DSHOW]
    if backend_name == "msmf":
        return [cv2.CAP_MSMF]
    if backend_name == "any":
        return [cv2.CAP_ANY]
    return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]


def open_camera(source: int, backend_name: str, scan_sources: bool) -> tuple[cv2.VideoCapture, int, int]:
    indices = [source]
    if scan_sources:
        indices = list(dict.fromkeys([source, *range(max(0, source - 2), source + 4)]))

    for index in indices:
        for backend in backend_candidates(backend_name):
            capture = cv2.VideoCapture(index, backend)
            if capture.isOpened():
                return capture, index, backend
            capture.release()

    raise RuntimeError(
        f"Could not open any camera. Tried source(s) {indices} with backend '{backend_name}'."
    )


def main() -> None:
    args = parse_args()

    model_asset_path = ensure_model_asset(args.model_asset)

    # Initialize MediaPipe Tasks FaceLandmarker (compatible with mediapipe 0.10.35+)
    base_options = mp.tasks.BaseOptions(model_asset_path=model_asset_path)
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
    )
    face_landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    phone_model = YOLO(args.phone_model)

    # Focus scorer
    scorer = FocusScorer()

    # Initialize camera
    capture, opened_source, opened_backend = open_camera(args.source, args.camera_backend, args.scan_sources)

    db = None
    session_id = None
    if not args.disable_db:
        db = FocusDatabase(args.db_path)
        session_id = db.start_session(
            metadata={
                "source": opened_source,
                "backend": opened_backend,
                "yaw_threshold": args.yaw_threshold,
                "pitch_threshold": args.pitch_threshold,
                "ear_threshold": args.ear_threshold,
                "phone_confidence": args.phone_confidence,
            }
        )
        db.save_detection_config(
            user_id=None,
            config={
                "ear_threshold": args.ear_threshold,
                "drowsy_duration_sec": 3.0,
                "gaze_away_limit_sec": 5.0,
                "pitch_threshold_deg": args.pitch_threshold,
                "yaw_threshold_deg": args.yaw_threshold,
                "deduction_rate": 1.0,
                "recovery_rate": 1.0,
            },
        )

    print(f"Using camera index: {opened_source}")
    print(f"Using camera backend: {opened_backend}")
    print(f"EAR threshold: {args.ear_threshold}")
    print(f"Yaw threshold: {args.yaw_threshold}°")
    print(f"Pitch threshold: {args.pitch_threshold}°")
    if db is not None:
        print(f"SQLite DB: {args.db_path}")
        print(f"Session ID: {session_id}")
    print("Press q to quit.")

    last_time = time.time()
    smoothed_pitch = 0.0
    smoothed_yaw = 0.0
    pose_alpha = 0.18
    effective_yaw_threshold = max(40.0, args.yaw_threshold * 1.4)
    effective_pitch_threshold = max(28.0, args.pitch_threshold * 1.4)
    drowsiness_counter = 0
    max_drowsiness_frames = 30  # ~3 seconds at 10 FPS
    black_frame_count = 0
    focus_sum = 0.0
    focus_samples = 0

    phone_event_active = False
    phone_event_start = 0.0
    look_away_event_active = False
    look_away_event_start = 0.0
    drowsy_event_active = False
    drowsy_event_start = 0.0

    try:
        while True:
            success, frame = capture.read()
            if not success:
                print("Failed to read frame from camera.")
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
            results = face_landmarker.detect(mp_image)

            # Calculate FPS and frame delta
            current_time = time.time()
            dt = current_time - last_time
            fps = 1.0 / max(dt, 1e-6)
            last_time = current_time

            h, w, c = frame.shape

            if float(np.mean(frame)) < 1.0:
                black_frame_count += 1
            else:
                black_frame_count = 0

            face_landmarks = get_face_landmarks(results)
            focus_score = scorer.get_score()

            if face_landmarks is None:
                pitch = yaw = roll = 0.0
                avg_ear = 0.0
                is_drowsy = False
                is_looking_away = False
                phone_visible = False
                phone_boxes = []
            else:
                # Get head pose
                pitch, yaw, roll = get_head_pose(face_landmarks)

                # Get eye landmarks for EAR calculation
                # Right eye: landmarks 33, 160, 158, 133, 153, 144
                right_eye = [
                    (face_landmarks[33].x * w, face_landmarks[33].y * h),
                    (face_landmarks[160].x * w, face_landmarks[160].y * h),
                    (face_landmarks[158].x * w, face_landmarks[158].y * h),
                    (face_landmarks[133].x * w, face_landmarks[133].y * h),
                    (face_landmarks[153].x * w, face_landmarks[153].y * h),
                    (face_landmarks[144].x * w, face_landmarks[144].y * h),
                ]

                # Left eye: landmarks 362, 385, 387, 263, 373, 380
                left_eye = [
                    (face_landmarks[362].x * w, face_landmarks[362].y * h),
                    (face_landmarks[385].x * w, face_landmarks[385].y * h),
                    (face_landmarks[387].x * w, face_landmarks[387].y * h),
                    (face_landmarks[263].x * w, face_landmarks[263].y * h),
                    (face_landmarks[373].x * w, face_landmarks[373].y * h),
                    (face_landmarks[380].x * w, face_landmarks[380].y * h),
                ]

                # Calculate EAR
                right_ear = calculate_ear(right_eye)
                left_ear = calculate_ear(left_eye)
                avg_ear = (right_ear + left_ear) / 2

                # Detect drowsiness
                is_drowsy = avg_ear < args.ear_threshold
                if is_drowsy:
                    drowsiness_counter += 1
                else:
                    drowsiness_counter = max(0, drowsiness_counter - 1)

                drowsiness_duration = drowsiness_counter / max(fps, 1)

                # Detect looking away
                smoothed_pitch = (1.0 - pose_alpha) * smoothed_pitch + pose_alpha * pitch
                smoothed_yaw = (1.0 - pose_alpha) * smoothed_yaw + pose_alpha * yaw
                is_looking_away = abs(smoothed_yaw) > effective_yaw_threshold or abs(smoothed_pitch) > effective_pitch_threshold

            # Detect phone visibility with YOLO (cell phone class in COCO = 67)
            phone_results = phone_model.predict(frame, conf=args.phone_confidence, verbose=False)
            phone_visible = False
            phone_boxes = []
            for box in phone_results[0].boxes:
                class_id = int(box.cls[0]) if box.cls is not None else -1
                if class_id == 67:
                    phone_visible = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    phone_boxes.append((x1, y1, x2, y2))

                # Update focus scorer
                scorer.update(phone_visible=phone_visible, is_looking_away=is_looking_away, ear=avg_ear, dt=dt)
                focus_score = scorer.get_score()
                focus_sum += focus_score
                focus_samples += 1

                if db is not None and session_id is not None:
                    db.log_snapshot(session_id, focus_score)

                if db is not None and session_id is not None:
                    if phone_visible and not phone_event_active:
                        phone_event_active = True
                        phone_event_start = current_time
                        db.log_distraction_event(
                            session_id,
                            "PHONE",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)),
                            duration_sec=0.1,
                            score_impact=0.0,
                            details={"state": "start"},
                        )
                    elif (not phone_visible) and phone_event_active:
                        phone_event_active = False
                        db.log_distraction_event(
                            session_id,
                            "PHONE",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(phone_event_start)),
                            duration_sec=max(current_time - phone_event_start, 0.1),
                            score_impact=0.0,
                            details={"state": "end"},
                        )

                    if is_looking_away and not look_away_event_active:
                        look_away_event_active = True
                        look_away_event_start = current_time
                        db.log_distraction_event(
                            session_id,
                            "LOOKING_AWAY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)),
                            duration_sec=0.1,
                            score_impact=0.0,
                            details={"yaw": smoothed_yaw, "pitch": smoothed_pitch, "state": "start"},
                        )
                    elif (not is_looking_away) and look_away_event_active:
                        look_away_event_active = False
                        db.log_distraction_event(
                            session_id,
                            "LOOKING_AWAY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(look_away_event_start)),
                            duration_sec=max(current_time - look_away_event_start, 0.1),
                            score_impact=0.0,
                            details={"yaw": smoothed_yaw, "pitch": smoothed_pitch, "state": "end"},
                        )

                    if is_drowsy and not drowsy_event_active:
                        drowsy_event_active = True
                        drowsy_event_start = current_time
                        db.log_distraction_event(
                            session_id,
                            "DROWSY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)),
                            duration_sec=0.1,
                            score_impact=0.0,
                            details={"ear": avg_ear, "state": "start"},
                        )
                    elif (not is_drowsy) and drowsy_event_active:
                        drowsy_event_active = False
                        db.log_distraction_event(
                            session_id,
                            "DROWSY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(drowsy_event_start)),
                            duration_sec=max(current_time - drowsy_event_start, 0.1),
                            score_impact=0.0,
                            details={"ear": avg_ear, "state": "end"},
                        )

            # Draw landmarks on face
            if face_landmarks is not None and hasattr(face_landmarks, "__iter__"):
                for landmark in face_landmarks:
                    x, y = int(landmark.x * w), int(landmark.y * h)
                    cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            for x1, y1, x2, y2 in phone_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, "PHONE", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

            # Display info
            y_offset = 30
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 25
            cv2.putText(frame, f"Pitch: {pitch:.1f}°", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)
            y_offset += 25
            cv2.putText(frame, f"Yaw: {yaw:.1f}°", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)
            y_offset += 25
            cv2.putText(frame, f"Roll: {roll:.1f}°", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)

            y_offset += 25
            cv2.putText(frame, f"EAR (Avg): {avg_ear:.2f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            y_offset += 25

            # Display drowsiness status
            drowsiness_color = (0, 0, 255) if is_drowsy else (0, 255, 0)
            drowsiness_text = f"DROWSY ({drowsiness_duration:.1f}s)" if is_drowsy else "AWAKE"
            cv2.putText(frame, drowsiness_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, drowsiness_color, 2)
            y_offset += 25

            # Display looking away status
            looking_away_color = (0, 0, 255) if is_looking_away else (0, 255, 0)
            looking_away_text = "LOOKING AWAY" if is_looking_away else "FOCUSED"
            cv2.putText(frame, looking_away_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, looking_away_color, 2)
            y_offset += 25
            cv2.putText(
                frame,
                f"Focus zone: yaw<{effective_yaw_threshold:.0f} pitch<{effective_pitch_threshold:.0f}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            # Display focus score
            y_offset += 25
            cv2.putText(frame, f"Focus: {focus_score:.0f}%", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            if args.score_debug:
                y_offset += 25
                cv2.putText(frame, f"LookAway: {is_looking_away}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"Phone: {phone_visible}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"EAR raw: {avg_ear:.3f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"Yaw smoothed: {smoothed_yaw:.1f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"Pitch smoothed: {smoothed_pitch:.1f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            else:
                cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if black_frame_count >= 10:
                cv2.putText(
                    frame,
                    "Black camera feed: try --scan-sources or --camera-backend msmf",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("MediaPipe Head Pose & Eye State", frame)
            if is_drowsy:
                drowsiness_counter += 1
            else:
                drowsiness_counter = max(0, drowsiness_counter - 1)

            drowsiness_duration = drowsiness_counter / max(fps, 1)

            # Detect looking away
            smoothed_pitch = (1.0 - pose_alpha) * smoothed_pitch + pose_alpha * pitch
            smoothed_yaw = (1.0 - pose_alpha) * smoothed_yaw + pose_alpha * yaw
            is_looking_away = abs(smoothed_yaw) > effective_yaw_threshold or abs(smoothed_pitch) > effective_pitch_threshold

            # Detect phone visibility with YOLO (cell phone class in COCO = 67)
            phone_results = phone_model.predict(frame, conf=args.phone_confidence, verbose=False)
            phone_visible = False
            phone_boxes = []
            for box in phone_results[0].boxes:
                class_id = int(box.cls[0]) if box.cls is not None else -1
                if class_id == 67:
                    phone_visible = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    phone_boxes.append((x1, y1, x2, y2))

                # Update focus scorer
                scorer.update(phone_visible=phone_visible, is_looking_away=is_looking_away, ear=avg_ear, dt=dt)
                focus_score = scorer.get_score()
                focus_sum += focus_score
                focus_samples += 1

                if db is not None and session_id is not None:
                    db.log_snapshot(session_id, focus_score)

                if db is not None and session_id is not None:
                    if phone_visible and not phone_event_active:
                        phone_event_active = True
                        phone_event_start = current_time
                        db.log_distraction_event(
                            session_id,
                            "PHONE",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)),
                            duration_sec=0.1,
                            score_impact=0.0,
                            details={"state": "start"},
                        )
                    elif (not phone_visible) and phone_event_active:
                        phone_event_active = False
                        db.log_distraction_event(
                            session_id,
                            "PHONE",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(phone_event_start)),
                            duration_sec=max(current_time - phone_event_start, 0.1),
                            score_impact=0.0,
                            details={"state": "end"},
                        )

                    if is_looking_away and not look_away_event_active:
                        look_away_event_active = True
                        look_away_event_start = current_time
                        db.log_distraction_event(
                            session_id,
                            "LOOKING_AWAY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)),
                            duration_sec=0.1,
                            score_impact=0.0,
                            details={"yaw": smoothed_yaw, "pitch": smoothed_pitch, "state": "start"},
                        )
                    elif (not is_looking_away) and look_away_event_active:
                        look_away_event_active = False
                        db.log_distraction_event(
                            session_id,
                            "LOOKING_AWAY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(look_away_event_start)),
                            duration_sec=max(current_time - look_away_event_start, 0.1),
                            score_impact=0.0,
                            details={"yaw": smoothed_yaw, "pitch": smoothed_pitch, "state": "end"},
                        )

                    if is_drowsy and not drowsy_event_active:
                        drowsy_event_active = True
                        drowsy_event_start = current_time
                        db.log_distraction_event(
                            session_id,
                            "DROWSY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(current_time)),
                            duration_sec=0.1,
                            score_impact=0.0,
                            details={"ear": avg_ear, "state": "start"},
                        )
                    elif (not is_drowsy) and drowsy_event_active:
                        drowsy_event_active = False
                        db.log_distraction_event(
                            session_id,
                            "DROWSY",
                            start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(drowsy_event_start)),
                            duration_sec=max(current_time - drowsy_event_start, 0.1),
                            score_impact=0.0,
                            details={"ear": avg_ear, "state": "end"},
                        )

            # Draw landmarks on face
            for landmark in face_landmarks or []:
                x, y = int(landmark.x * w), int(landmark.y * h)
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            for x1, y1, x2, y2 in phone_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
                cv2.putText(frame, "PHONE", (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

            # Display info
            y_offset = 30
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            y_offset += 25
            cv2.putText(frame, f"Pitch: {pitch:.1f}°", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)
            y_offset += 25
            cv2.putText(frame, f"Yaw: {yaw:.1f}°", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)
            y_offset += 25
            cv2.putText(frame, f"Roll: {roll:.1f}°", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 1)

            y_offset += 25
            cv2.putText(frame, f"EAR (Avg): {avg_ear:.2f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            y_offset += 25

            # Display drowsiness status
            drowsiness_color = (0, 0, 255) if is_drowsy else (0, 255, 0)
            drowsiness_text = f"DROWSY ({drowsiness_duration:.1f}s)" if is_drowsy else "AWAKE"
            cv2.putText(frame, drowsiness_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, drowsiness_color, 2)
            y_offset += 25

            # Display looking away status
            looking_away_color = (0, 0, 255) if is_looking_away else (0, 255, 0)
            looking_away_text = "LOOKING AWAY" if is_looking_away else "FOCUSED"
            cv2.putText(frame, looking_away_text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.7, looking_away_color, 2)
            y_offset += 25
            cv2.putText(
                frame,
                f"Focus zone: yaw<{effective_yaw_threshold:.0f} pitch<{effective_pitch_threshold:.0f}",
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )

            # Display focus score
            y_offset += 25
            cv2.putText(frame, f"Focus: {focus_score:.0f}%", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

            if args.score_debug:
                y_offset += 25
                cv2.putText(frame, f"LookAway: {is_looking_away}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"Phone: {phone_visible}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"EAR raw: {avg_ear:.3f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"Yaw smoothed: {smoothed_yaw:.1f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                y_offset += 22
                cv2.putText(frame, f"Pitch smoothed: {smoothed_pitch:.1f}", (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            else:
                cv2.putText(frame, "No face detected", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if black_frame_count >= 10:
                cv2.putText(
                    frame,
                    "Black camera feed: try --scan-sources or --camera-backend msmf",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("MediaPipe Head Pose & Eye State", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
        face_landmarker.close()

        if db is not None and session_id is not None:
            end_time = time.time()
            if phone_event_active:
                db.log_distraction_event(
                    session_id,
                    "PHONE",
                    start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(phone_event_start)),
                    duration_sec=max(end_time - phone_event_start, 0.1),
                    score_impact=0.0,
                    details={"state": "end"},
                )
            if look_away_event_active:
                db.log_distraction_event(
                    session_id,
                    "LOOKING_AWAY",
                    start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(look_away_event_start)),
                    duration_sec=max(end_time - look_away_event_start, 0.1),
                    score_impact=0.0,
                    details={"state": "end"},
                )
            if drowsy_event_active:
                db.log_distraction_event(
                    session_id,
                    "DROWSY",
                    start_time=time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(drowsy_event_start)),
                    duration_sec=max(end_time - drowsy_event_start, 0.1),
                    score_impact=0.0,
                    details={"state": "end"},
                )

            avg_focus = (focus_sum / focus_samples) if focus_samples > 0 else scorer.get_score()
            min_focus = min((row[0] for row in db.conn.execute("SELECT focus_score FROM score_snapshot WHERE session_id = ?", (session_id,)).fetchall()), default=avg_focus)
            total_distraction_sec = int(sum(row[0] for row in db.conn.execute("SELECT duration_sec FROM distraction_event WHERE session_id = ?", (session_id,)).fetchall()))
            db.end_session(session_id=session_id, average_focus_score=avg_focus, min_focus_score=min_focus, total_distraction_sec=total_distraction_sec)
            db.close()


if __name__ == "__main__":
    main()
