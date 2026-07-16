"""
test_camera.py - สแกนและทดสอบกล้อง USB บน PYNQ-Z2
รันด้วย: sudo /usr/local/share/pynq-venv/bin/python3 test_camera.py
"""
import cv2
import os
import subprocess

print("=" * 55)
print("  Camera Diagnostic Tool for PYNQ-Z2")
print("=" * 55)

# --- 1. แสดง /dev/video* ทั้งหมด ---
print("\n[1] Scanning /dev/video* devices:")
try:
    import glob
    devs = glob.glob('/dev/video*')
    if devs:
        for d in sorted(devs):
            print(f"  Found: {d}")
    else:
        print("  *** No /dev/video* found. Camera might not be connected. ***")
except Exception as e:
    print(f"  Error: {e}")

# --- 2. ลองเปิดกล้องทีละ index ---
print("\n[2] Trying VideoCapture indices 0-5:")
working_index = None
for idx in range(6):
    cap = cv2.VideoCapture(idx)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"  OK  Index {idx}: frame size {w}x{h}")
            if working_index is None:
                working_index = idx
                save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'cam_test_idx{idx}.jpg')
                cv2.imwrite(save_path, frame)
                print(f"     Saved test frame -> {save_path}")
        else:
            print(f"  WARN idx={idx} opened but no frame")
        cap.release()
    else:
        print(f"  FAIL idx={idx}")

# --- 3. ลอง V4L2 backend (Linux) ---
print("\n[3] Trying V4L2 backend (CAP_V4L2):")
for idx in range(4):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"  OK  V4L2 Index {idx}: frame size {w}x{h}")
            if working_index is None:
                working_index = idx
        else:
            print(f"  WARN V4L2 Index {idx}: Opened but cannot read frame")
        cap.release()
    else:
        print(f"  FAIL V4L2 Index {idx}: Cannot open")

# --- 4. สรุปผล ---
print("\n" + "=" * 55)
if working_index is not None:
    print(f"  RESULT: Use camera index = {working_index}")
    print(f"  Modify main_app.py:")
    print(f"     camera = cv2.VideoCapture({working_index})")
else:
    print("  RESULT: No working camera found!")
    print("  Check:")
    print("     1. USB camera connected?")
    print("     2. Run: lsusb")
    print("     3. Run: dmesg | tail -20")
    print("     4. Run: ls -la /dev/video*")
print("=" * 55)
