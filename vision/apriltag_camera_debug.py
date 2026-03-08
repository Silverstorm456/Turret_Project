import cv2
from pupil_apriltags import Detector

cap = cv2.VideoCapture(0)

# Try a simpler camera mode first
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

detector = Detector(
    families="tag36h11",
    nthreads=1,
    quad_decimate=1.0,
    quad_sigma=0.0,
    refine_edges=1,
)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    results = detector.detect(gray)

    display = frame.copy()

    for tag in results:
        corners = tag.corners.astype(int)
        center = tag.center.astype(int)

        for i in range(4):
            pt1 = tuple(corners[i])
            pt2 = tuple(corners[(i + 1) % 4])
            cv2.line(display, pt1, pt2, (0, 255, 0), 2)

        cv2.circle(display, tuple(center), 5, (0, 0, 255), -1)
        cv2.putText(
            display,
            f"ID {tag.tag_id}",
            (center[0], center[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 0, 0),
            2
        )

    cv2.putText(
        display,
        f"Detections: {len(results)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (0, 255, 0),
        2
    )

    cv2.imshow("Camera", display)
    cv2.imshow("Gray", gray)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("s"):
        cv2.imwrite("camera_frame.png", frame)
        cv2.imwrite("camera_gray.png", gray)
        print("Saved camera_frame.png and camera_gray.png")

cap.release()
cv2.destroyAllWindows()