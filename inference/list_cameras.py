"""
Quick utility: lists camera indices OpenCV can see, showing a preview
window for each so you can identify which index is "OBS Virtual Camera".

Run this first, before live_inference.py, if you're not sure which
camera index to use.

Usage:
    python list_cameras.py
"""
import cv2

print("Probing camera indices 0-9...")
print("A window will pop up for each camera found. Press any key to move to the next one.")
print("Note the index number in the window title -- you'll need it for live_inference.py\n")

for i in range(10):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)  # CAP_DSHOW is faster to open/fail on Windows
    if not cap.isOpened():
        cap.release()
        continue

    ret, frame = cap.read()
    if not ret or frame is None:
        cap.release()
        continue

    print(f"Camera index {i}: working, frame size {frame.shape[1]}x{frame.shape[0]}")
    cv2.imshow(f"Camera index {i} -- press any key for next", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cap.release()

print("\nDone. Use the index that showed your OBS Virtual Camera feed in live_inference.py")
