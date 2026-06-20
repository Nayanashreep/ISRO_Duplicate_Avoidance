import cv2
import numpy as np

# Initialize the global ORB detector and matcher
# We use max features = 5000 and lower fastThreshold to find features even on dirt/sand
_orb = cv2.ORB_create(nfeatures=5000, fastThreshold=10)
_matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

def extract_orb(img_bgr: np.ndarray):
    """
    Extracts ORB keypoints and descriptors from an image.
    Returns: (keypoints, descriptors)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    kps, descs = _orb.detectAndCompute(gray, None)
    return kps, descs

def find_target_orb(seed_kps, seed_descs, frame_kps, frame_descs, seed_shape, min_inliers=10):
    """
    Matches ORB features and computes homography to find the target object.
    Returns: (center_x, center_y, bounding_polygon, inlier_count)
    If match fails or inliers < min_inliers, returns (None, None, None, inliers)
    """
    if seed_descs is None or frame_descs is None or len(seed_descs) < 4 or len(frame_descs) < 4:
        return None, None, None, 0

    # Match descriptors
    matches = _matcher.match(seed_descs, frame_descs)
    
    # Filter matches by Hamming distance (ORB max is 256, < 50 is very good, < 65 is decent)
    good_matches = [m for m in matches if m.distance < 65]
    
    # Sort matches by distance (best first)
    good_matches = sorted(good_matches, key=lambda x: x.distance)
    
    # Take the top N matches
    good_matches = good_matches[:min(200, len(good_matches))]
    
    if len(good_matches) < 4:
        return None, None, None, 0

    # Extract coordinates of matched keypoints
    src_pts = np.float32([seed_kps[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([frame_kps[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # Compute Homography using RANSAC
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is None or mask is None:
        return None, None, None, 0
        
    inliers = int(mask.sum())
    
    if inliers < min_inliers:
        return None, None, None, inliers

    # Transform the seed image corners to find the object in the frame
    h, w = seed_shape[:2]
    corners = np.float32([[0, 0], [0, h - 1], [w - 1, h - 1], [w - 1, 0]]).reshape(-1, 1, 2)

    try:
        dst = cv2.perspectiveTransform(corners, H)
    except cv2.error:
        return None, None, None, inliers

    # Calculate the center of the found object
    M = cv2.moments(dst)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return cx, cy, np.int32(dst), inliers
        
    return None, None, None, inliers
