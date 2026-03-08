import cv2
from pupil_apriltags import Detector

# CHANGE THIS to the actual path of the downloaded official tag image
image_path = r"C:\Users\aayan\OneDrive\Desktop\Turret_Project\vision\tag36_11_00001.png"

img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Failed to load image:", image_path)
    raise SystemExit

print("Loaded image shape:", img.shape)
print("dtype:", img.dtype)

detector = Detector(
    families="tag36h11",
    nthreads=1,
    quad_decimate=1.0,
    quad_sigma=0.0,
    refine_edges=1,
)

results = detector.detect(img)

print("detections:", len(results))

for tag in results:
    print("Detected tag ID:", tag.tag_id)
    print("Center:", tag.center)
    print("Corners:", tag.corners)

    corners = tag.corners.astype(int)
    center = tag.center.astype(int)

    color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for i in range(4):
        pt1 = tuple(corners[i])
        pt2 = tuple(corners[(i + 1) % 4])
        cv2.line(color, pt1, pt2, (0, 255, 0), 2)

    cv2.circle(color, tuple(center), 5, (0, 0, 255), -1)
    cv2.putText(
        color,
        f"ID {tag.tag_id}",
        (center[0], center[1] - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 0, 0),
        2
    )

    cv2.imshow("Detected Image", color)
    cv2.waitKey(0)

cv2.imshow("Raw Image", img)
cv2.waitKey(0)
cv2.destroyAllWindows()