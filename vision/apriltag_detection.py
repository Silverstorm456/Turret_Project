

import cv2
import numpy as np
import time

try:
    from pupil_apriltags import Detector
except ImportError:
    print("Error: pupil-apriltags not installed.")
    print("Install it with: pip install pupil-apriltags")
    exit(1)


class AprilTagDetector:


    def __init__(
        self,
        camera_id: int = 0,
        tag_family: str = "tag36h11",
        tag_size: float = 0.1,  # Tag size in meters (10cm default)
        camera_params: tuple = None,  # (fx, fy, cx, cy)
    ):
        """
        Initialize the AprilTag detector.

        Args:
            camera_id: The camera device ID (default 0)
            tag_family: AprilTag family to detect (default "tag36h11")
            tag_size: Physical size of the tag in meters (for pose estimation)
            camera_params: Camera intrinsic parameters (fx, fy, cx, cy)
                          If None, pose estimation will be disabled
        """
        self.camera_id = camera_id
        self.tag_size = tag_size
        self.camera_params = camera_params

        # Initialize the AprilTag detector
        self.detector = Detector(
            families=tag_family,
             nthreads=1,
             quad_decimate=1.0,
              quad_sigma=0.0,
              refine_edges=1,
              decode_sharpening=0.25,
        )

        # Initialize video capture
        self.cap = None
        self.frame_width = 0
        self.frame_height = 0

        # Performance tracking
        self.fps = 0.0
        self.last_frame_time = time.time()
        self.fps_update_interval = 0.5  # Update FPS every 0.5 seconds
        self.frame_count = 0
        self.fps_timer = time.time()

    def start_camera(self) -> bool:
        """
        Initialize and start the camera.

        Returns:
            True if camera started successfully, False otherwise
        """
        self.cap = cv2.VideoCapture(self.camera_id)

        if not self.cap.isOpened():
            print(f"Error: Could not open camera {self.camera_id}")
            return False

        # Get frame dimensions
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"Camera started: {self.frame_width}x{self.frame_height}")

        # If no camera params provided, estimate based on frame size
        if self.camera_params is None:
            # Rough estimate assuming ~60 degree FOV
            fx = fy = self.frame_width * 0.8
            cx = self.frame_width / 2
            cy = self.frame_height / 2
            self.camera_params = (fx, fy, cx, cy)
            print(f"Using estimated camera params: fx={fx:.1f}, fy={fy:.1f}, cx={cx:.1f}, cy={cy:.1f}")
            print("Note: For accurate pose estimation, calibrate your camera.")

        return True

    def stop_camera(self):
        """Release the camera resource."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def detect_tags(self, frame: np.ndarray) -> list:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = self.detector.detect(gray)
        return detections   

    def update_fps(self):
        """Update the FPS calculation."""
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.fps_timer

        if elapsed >= self.fps_update_interval:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_timer = current_time

    def get_frame_center(self) -> tuple:
        """Get the center point of the frame."""
        return (self.frame_width // 2, self.frame_height // 2)

    def calculate_target_error(self, tag_center: tuple) -> tuple:
        """
        Calculate the error between tag center and frame center.
        This is used for closed-loop tracking.

        Args:
            tag_center: (x, y) position of tag center in pixels

        Returns:
            (error_x, error_y) in pixels. Positive = tag is right/below center.
        """
        frame_center = self.get_frame_center()
        error_x = tag_center[0] - frame_center[0]
        error_y = tag_center[1] - frame_center[1]
        return (error_x, error_y)

    def draw_detections(self, frame: np.ndarray, detections: list) -> np.ndarray:
        """
        Draw detected tags on the frame with annotations.

        Args:
            frame: The original BGR frame
            detections: List of detected tags

        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        frame_center = self.get_frame_center()

        # Draw frame center crosshair
        cv2.drawMarker(
            annotated,
            frame_center,
            (0, 255, 255),  # Yellow
            cv2.MARKER_CROSS,
            20,
            2,
        )

        for detection in detections:
            # Get tag corners
            corners = detection.corners.astype(int)

            # Draw tag outline
            cv2.polylines(
                annotated,
                [corners],
                isClosed=True,
                color=(0, 255, 0),  # Green
                thickness=2,
            )

            # Draw corner points
            for i, corner in enumerate(corners):
                color = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)][i]
                cv2.circle(annotated, tuple(corner), 5, color, -1)

            # Get tag center
            center = detection.center.astype(int)
            cv2.circle(annotated, tuple(center), 5, (0, 0, 255), -1)

            # Draw line from frame center to tag center
            cv2.line(annotated, frame_center, tuple(center), (255, 0, 255), 1)

            # Calculate error for display
            error = self.calculate_target_error(tuple(center))

            # Display tag info
            tag_id = detection.tag_id
            info_y = center[1] - 40

            cv2.putText(
                annotated,
                f"ID: {tag_id}",
                (center[0] - 30, info_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                annotated,
                f"Err: ({error[0]:+d}, {error[1]:+d})",
                (center[0] - 50, info_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )

            # If pose is available, display distance
            if detection.pose_t is not None:
                distance = np.linalg.norm(detection.pose_t)
                cv2.putText(
                    annotated,
                    f"Dist: {distance:.2f}m",
                    (center[0] - 50, info_y + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 128, 0),
                    1,
                )

        # Display FPS and detection count
        cv2.putText(
            annotated,
            f"FPS: {self.fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            annotated,
            f"Tags: {len(detections)}",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

        return annotated

    def run(self, display: bool = True, target_tag_id: int = None):
        """
        Main detection loop.

        Args:
            display: Whether to show the video window
            target_tag_id: If specified, only track this tag ID
        """
        if not self.start_camera():
            return

        print("\nAprilTag Detection Running")
        print("Press 'q' to quit")
        print("-" * 40)

        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Error: Failed to read frame")
                    break

                # Detect tags
                detections = self.detect_tags(frame)

                # Update FPS
                self.update_fps()

                # Filter for target tag if specified
                if target_tag_id is not None:
                    detections = [d for d in detections if d.tag_id == target_tag_id]

                # Print detection info
                for detection in detections:
                    center = tuple(detection.center.astype(int))
                    error = self.calculate_target_error(center)

                    print(
                        f"Tag {detection.tag_id}: "
                        f"center=({center[0]}, {center[1]}) "
                        f"error=({error[0]:+d}, {error[1]:+d})",
                        end=""
                    )

                    if detection.pose_t is not None:
                        dist = np.linalg.norm(detection.pose_t)
                        print(f" dist={dist:.2f}m", end="")

                    print()  # Newline

                # Display if requested
                if display:
                    annotated = self.draw_detections(frame, detections)
                    cv2.imshow("AprilTag Detection", annotated)

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

        finally:
            self.stop_camera()
            cv2.destroyAllWindows()
            print("\nDetection stopped.")


def main():
    """Main entry point for standalone execution."""
    # Create detector with default settings
    # tag36h11 is the most common AprilTag family
    detector = AprilTagDetector(
        camera_id=0,
        tag_family="tag36h11",
        tag_size=0.1,  # 10cm tags - adjust to your actual tag size
    )

    # Run the detection loop
    detector.run(display=True)


if __name__ == "__main__":
    main()
