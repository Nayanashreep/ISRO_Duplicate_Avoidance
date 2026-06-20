import rclpy
from rclpy.node import Node
import cv2

class ImageMatchingNode(Node):

    def __init__(self):
        super().__init__('image_matching_node')

        self.get_logger().info('Feature Detection Started')

        cap = cv2.VideoCapture('/home/nayana/uav_ws/sample-5s.mp4')

        orb = cv2.ORB_create(nfeatures=500)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            keypoints, descriptors = orb.detectAndCompute(gray, None)

            frame = cv2.drawKeypoints(
                frame,
                keypoints,
                None,
                color=(0,255,0),
                flags=0
            )

            cv2.putText(
                frame,
                f'Features: {len(keypoints)}',
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,0,255),
                2
            )

            cv2.imshow("Duplicate Avoidance Vision", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


def main(args=None):

    rclpy.init(args=args)

    node = ImageMatchingNode()

    rclpy.spin(node)

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
