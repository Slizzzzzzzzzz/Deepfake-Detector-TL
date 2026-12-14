
import cv2
import mediapipe as mp
import numpy as np

#load image
def load_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Image could not be loaded!")
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb
#detect and extract faces
def detect_and_extract_faces(img_rgb, padding=0.2):
    # Initialize MediaPipe face detector
    mp_face_detection = mp.solutions.face_detection
    face_detector = mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
    )
    # Detect faces
    results = face_detector.process(img_rgb)
    face_images = []
    bounding_boxes = []
    height, width, _ = img_rgb.shape
    if results.detections:
        for detection in results.detections:
            # Get relative bounding box
            bbox = detection.location_data.relative_bounding_box
            # Convert relative coordinates into pixels
            x = int(bbox.xmin * width)
            y = int(bbox.ymin * height)
            w = int(bbox.width * width)
            h = int(bbox.height * height)
            # Add padding around the face
            pad_x = int(w * padding)
            pad_y = int(h * padding)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(width, x + w + pad_x)
            y2 = min(height, y + h + pad_y)
            # Extract face
            face = img_rgb[y1:y2, x1:x2]
            if face.size == 0:
                continue
            face_images.append(face)
            bounding_boxes.append((x1, y1, x2, y2))
    face_detector.close()
    return face_images, bounding_boxes