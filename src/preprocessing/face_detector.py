import mediapipe as mp
import numpy as np
import os
import cv2 as cv

class FaceDetector:

    def __init__(self, min_detection_confidence = 0.6, padding = 0.2):

        self.mp_face = mp.solutions.face_detection
        self.detector = self.mp_face.FaceDetection(min_detection_confidence = min_detection_confidence)

        self.padding = padding

    def detect_and_crop(self, frame, target_size = (224, 224)):

        h, w, _ = frame.shape
        
        result = self.detector.process(frame)

        if not result.detections:
            return None
        
        detection = result.detections[0]

        bbox = detection.location_data.relative_bounding_box

        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        pad_x = int(bw * self.padding)
        pad_y = int(bh * self.padding)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        face_crop = frame[y1:y2, x1:x2]

        if face_crop.size == 0 :
            return None
        
        face_resized = cv.resize(face_crop, target_size)

        return face_resized
    
    def process_frames(self, frames):

        faces = []
        skipped = 0

        for frame in frames:
            face = self.detect_and_crop(frame)
            if face is not None:
                faces.append(face)
            else:
                skipped += 1
        
        print(f"Faces detected: {len(faces)} | Frames skipped (no face): {skipped}")
        return faces