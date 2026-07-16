from flask import Flask, render_template, Response, jsonify, request
import cv2
import numpy as np
import threading
import time
import os
import json
import base64
from db_manager import init_db, insert_record, get_recent_records, get_summary_stats
from yolo_detector import YoloDetector
from ml_classifier import MlClassifier
from hardware_control import HardwareController

app = Flask(__name__)

# Initialize subsystems
init_db()
detector = YoloDetector()
ml_clf = MlClassifier()
hardware = HardwareController()

# Camera instance (shared thread-safe)
camera = None
camera_lock = threading.Lock()

# Mapping from YOLO classes to nominal dimensions (mm) for DB recording
NOMINAL_SIZES = {
    'M3': 3.0,
    'M4': 4.0,
    'M5': 5.0,
    'M6': 6.0
}

def _try_open_camera(idx, backend=None):
    """ลองเปิดกล้อง index ที่กำหนด คืน cap object ถ้าได้ภาพจริง"""
    try:
        cap = cv2.VideoCapture(idx) if backend is None else cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            # กำหนดเป็น MJPG และความละเอียด 640x480 (จำเป็นมากสำหรับกล้อง USB บนบอร์ด PYNQ/ARM)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            # ปิด Autofocus และตั้งระยะโฟกัสเป็นค่าคงที่ (เพื่อความคมชัดแบบเรียลไทม์)
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # 0 = ปิด Auto Focus
            cap.set(cv2.CAP_PROP_FOCUS, 45)     # ล็อกระยะโฟกัสที่ระยะ 35 ซม. (ลองปรับค่าระหว่าง 30-80 ให้ชัดที่สุด)
            
            # เรียกคำสั่งควบคุมกล้องผ่านระบบปฏิบัติการ Linux (v4l2-ctl) อัตโนมัติเบื้องหลัง
            import subprocess
            try:
                # ปิด auto-focus
                subprocess.run(['v4l2-ctl', '-d', f'/dev/video{idx}', '-c', 'focus_auto=0'], capture_output=True)
                # ล็อคระยะโฟกัสที่ 45
                subprocess.run(['v4l2-ctl', '-d', f'/dev/video{idx}', '-c', 'focus_absolute=45'], capture_output=True)
                # ปรับเป็น Manual Exposure
                subprocess.run(['v4l2-ctl', '-d', f'/dev/video{idx}', '-c', 'exposure_auto=1'], capture_output=True)
                # ลดค่าความยาว exposure ลงเพื่อลดอาการเบลอของชิ้นงานสะท้อนแสง
                subprocess.run(['v4l2-ctl', '-d', f'/dev/video{idx}', '-c', 'exposure_absolute=150'], capture_output=True)
                print(f"[LinuxCamera] Applied focus/exposure configurations via v4l2-ctl on /dev/video{idx}")
            except Exception as v_err:
                print(f"[LinuxCamera] Note: Could not apply v4l2-ctl overrides: {v_err}")

            # ลองอ่านเฟรมทดสอบ
            ret, frame = cap.read()
            if ret and frame is not None:
                return cap
            cap.release()
    except Exception:
        pass
    return None

def get_camera():
    global camera
    with camera_lock:
        if camera is not None and camera.isOpened():
            return camera

        print("[Camera] Scanning for USB camera...")

        # ลอง default backend index 0-5
        for idx in range(6):
            cap = _try_open_camera(idx)
            if cap is not None:
                camera = cap
                print(f"[Camera] Connected: index={idx} (default backend)")
                return camera

        # ลอง V4L2 backend (Linux/PYNQ)
        for idx in range(6):
            cap = _try_open_camera(idx, cv2.CAP_V4L2)
            if cap is not None:
                camera = cap
                print(f"[Camera] Connected: index={idx} (V4L2 backend)")
                return camera

        print("[Camera] WARNING: No USB camera found. Running in simulated mode.")
        camera = None
        return None


# Auto-Inspect State Machine variables
auto_inspect_state = "IDLE"  # "IDLE", "SETTLING", "INSPECTED"
stable_frames_count = 0
empty_frames_count = 0
last_detected_count = 0
last_inspection_result = None
last_inspection_time = 0
state_lock = threading.Lock()

def generate_video_stream():
    """Generates a live video stream, processes objects with YOLO, and triggers auto-inspect."""
    global camera, auto_inspect_state, stable_frames_count, empty_frames_count, last_detected_count, last_inspection_result, last_inspection_time
    fail_count = 0
    frame_skip = 0

    while True:
        cap = get_camera()
        if cap is not None and cap.isOpened():
            success, frame = cap.read()
            if success and frame is not None:
                fail_count = 0
                frame_skip += 1
                
                # รันตรวจจับวัตถุทุกๆ 3 เฟรมเพื่อลดการใช้ CPU บนบอร์ด PYNQ-Z2
                if frame_skip >= 3:
                    frame_skip = 0
                    
                    # ตรวจสอบสภาพแวดล้อมจำลอง
                    mock_scratch = os.environ.get('MOCK_SCRATCH') == '1'
                    mock_invalid = os.environ.get('MOCK_INVALID_HOLE') == '1'
                    
                    # 1. รัน YOLOv8n ตรวจจับวัตถุบนเฟรมปัจจุบัน
                    detect_res = detector.detect(frame)
                    frame = detect_res['annotated_image']
                    
                    scratches = detect_res['scratches']
                    holes = detect_res['holes']
                    
                    total_objects = len(holes) + len(scratches)
                    
                    with state_lock:
                        if auto_inspect_state == "IDLE":
                            # ถ้าพบรูหรือรอย และชิ้นงานเริ่มนิ่ง
                            if total_objects > 0:
                                if total_objects == last_detected_count:
                                    stable_frames_count += 1
                                else:
                                    stable_frames_count = 1
                                    last_detected_count = total_objects
                                    
                                # ถ้านิ่งติดต่อกัน 3 เฟรมการตรวจ (ประมาณ 1 วินาที) -> เริ่มประมวลผลทันที!
                                if stable_frames_count >= 3:
                                    auto_inspect_state = "INSPECTED"
                                    stable_frames_count = 0
                                    empty_frames_count = 0
                                    
                                    # เรียกประมวลผลตรวจสอบชิ้นงาน
                                    last_inspection_result = run_inspection_pipeline(frame, scratches, holes)
                                    last_inspection_time = time.time()
                            else:
                                stable_frames_count = 0
                                last_detected_count = 0
                                
                        elif auto_inspect_state == "INSPECTED":
                            # รอจนกว่าชิ้นงานจะถูกถอดออก (วัตถุเป็น 0 ติดต่อกัน 3 ครั้ง)
                            if total_objects == 0:
                                empty_frames_count += 1
                                if empty_frames_count >= 3:
                                    auto_inspect_state = "IDLE"
                                    empty_frames_count = 0
                                    stable_frames_count = 0
                                    last_detected_count = 0
                                    print("[AutoInspect] Workpiece removed. Ready for next piece.")
                            else:
                                empty_frames_count = 0
                                
                            # วาดข้อความแจ้งเตือน "ตรวจแล้ว" บนหน้าสตรีม
                            cv2.putText(frame, "INSPECTED (OK/NG RECORDED)", (10, 40), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                fail_count += 1
                if fail_count >= 10:
                    print("[Camera] Lost connection, will rescan...")
                    with camera_lock:
                        if camera is not None:
                            camera.release()
                        camera = None
                    fail_count = 0
                frame = create_simulated_frame()
        else:
            frame = create_simulated_frame()
            time.sleep(0.1)

        ret, jpeg = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        frame_bytes = jpeg.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')



def create_simulated_frame():
    """Creates a gray test screen when no physical camera is found."""
    img = np.zeros((480, 640, 3), dtype=np.uint8) + 200
    cv2.putText(img, "SIMULATED FEED (No USB Camera)", (80, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (50, 50, 50), 2)
    return img

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Route that returns the live MJPEG stream."""
    return Response(generate_video_stream(), 
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/last_inspection', methods=['GET'])
def last_inspection():
    """Returns the latest auto-inspection results and current state-machine status."""
    global auto_inspect_state, last_inspection_result, last_inspection_time
    with state_lock:
        response = {
            'auto_state': auto_inspect_state,
            'result': last_inspection_result,
            'timestamp': last_inspection_time,
            'stats': get_summary_stats()
        }
    return jsonify(response)
def run_inspection_pipeline(frame, scratches, holes):
    """Processes features, runs Decision Tree classifier, saves to DB, and triggers hardware."""
    scratch_detected = len(scratches) > 0
    scratch_count = len(scratches)
    m3_count = len([h for h in holes if h['class_name'] == 'M3'])
    m4_count = len([h for h in holes if h['class_name'] == 'M4'])
    m5_count = len([h for h in holes if h['class_name'] == 'M5'])
    m6_count = len([h for h in holes if h['class_name'] == 'M6'])
    
    # Calculate average confidence across all detections
    confidences = [h['confidence'] for h in holes] + [s['confidence'] for s in scratches]
    avg_confidence = float(np.mean(confidences)) if len(confidences) > 0 else 0.0
    total_objects = len(holes) + scratch_count
    
    # Assemble feature vector dictionary
    ml_features = {
        'scratch_count': scratch_count,
        'm3_count': m3_count,
        'm4_count': m4_count,
        'm5_count': m5_count,
        'm6_count': m6_count,
        'avg_confidence': avg_confidence,
        'total_objects': total_objects
    }
    
    # 1. Predict final QC status using the Decision Tree Machine Learning Classifier
    status, pred_label = ml_clf.predict(ml_features)
    
    fail_reason = None
    if status == 'NG':
        if scratch_count > 0:
            fail_reason = "ML Classification: Scratch defect detected."
        elif total_objects == 0:
            fail_reason = "ML Classification: No objects/holes detected."
        elif m4_count > 0 or m6_count > 0:
            fail_reason = "ML Classification: Invalid hole size detected (Only M3 and M5 are valid)."
        else:
            fail_reason = "ML Classification: Quality checks failed (No valid M3 or M5 holes)."
            
    # Extract hole classifications and map to nominal sizes for DB
    hole_sizes = []
    classifications = []
    for h in holes:
        cls_name = h['class_name']
        classifications.append(cls_name)
        # Record nominal mm size based on classification label
        hole_sizes.append(NOMINAL_SIZES.get(cls_name, 0.0))
        
    # 2. Trigger Hardware GPIO Signals (Non-blocking)
    if status == "OK":
        threading.Thread(target=hardware.signal_pass).start()
    else:
        threading.Thread(target=hardware.signal_fail).start()
        
    # 3. Save Inspection Result to SQLite
    insert_record(
        status=status,
        scratch_detected=scratch_detected,
        hole_count=len(holes),
        hole_sizes=hole_sizes,
        classification=classifications,
        fail_reason=fail_reason
    )
    
    # 4. Save raw captured frame copy
    raw_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'latest_capture.jpg')
    cv2.imwrite(raw_path, frame)
    
    # 5. Generate base64 image for the response
    _, buffer = cv2.imencode('.jpg', frame)
    encoded_image = base64.b64encode(buffer).decode('utf-8')
    
    print(f"[AutoInspect] Result: {status} | Objects: {total_objects} | Reason: {fail_reason}")
    
    return {
        'status': status,
        'scratch_detected': scratch_detected,
        'hole_count': len(holes),
        'hole_sizes': hole_sizes,
        'classifications': classifications,
        'fail_reason': fail_reason,
        'image': f"data:image/jpeg;base64,{encoded_image}",
        'holes_details': [
            {'name': h['class_name'], 'box': h['box'], 'confidence': round(h['confidence'], 2)}
            for h in holes
        ],
        'ml_features': ml_features
    }

@app.route('/inspect', methods=['POST'])
def inspect():
    """Manually triggers the inspection sequence (using the button)."""
    req_data = request.get_json(silent=True) or {}
    if req_data.get('mock_scratch'):
        os.environ['MOCK_SCRATCH'] = '1'
    else:
        os.environ['MOCK_SCRATCH'] = '0'

    if req_data.get('mock_invalid_hole'):
        os.environ['MOCK_INVALID_HOLE'] = '1'
    else:
        os.environ['MOCK_INVALID_HOLE'] = '0'

    cap = get_camera()
    frame = None
    
    if cap is not None and cap.isOpened():
        for _ in range(5):
            cap.grab()
        success, frame = cap.read()
        
    if frame is None:
        print("Using simulated sample image for inspection.")
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 240
            
    # Run YOLOv8n object detection
    detect_res = detector.detect(frame)
    
    # Run the main pipeline
    res_dict = run_inspection_pipeline(
        detect_res['annotated_image'], 
        detect_res['scratches'], 
        detect_res['holes']
    )
    
    # Force auto inspect lock state to avoid double scan immediately
    global auto_inspect_state
    with state_lock:
        auto_inspect_state = "INSPECTED"
        
    # Append stats
    res_dict['stats'] = get_summary_stats()
    return jsonify(res_dict)

@app.route('/history', methods=['GET'])
def history():
    records = get_recent_records(15)
    return jsonify(records)

@app.route('/stats', methods=['GET'])
def stats():
    return jsonify(get_summary_stats())

if __name__ == '__main__':
    import socket

    def find_free_port(start=5000, end=5010):
        for port in range(start, end):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                try:
                    s.bind(('0.0.0.0', port))
                    return port
                except OSError:
                    continue
        raise RuntimeError("No free port found in range 5000-5010")

    port = find_free_port()
    print(f"\n{'='*50}")
    print(f"  QC Dashboard ready!")
    print(f"  Open browser at: http://0.0.0.0:{port}")
    print(f"  From PC/tablet:  http://<PYNQ-IP>:{port}")
    print(f"{'='*50}\n")
    app.run(host='0.0.0.0', port=port, debug=False)
