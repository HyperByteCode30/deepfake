import cv2 as cv
import numpy as np
import os



class FrameExtractor:
    
    def __init__ (self, frame_interval = 10 , max_frames = 50):
        """
        frame_interval: extract every Nth frame (10 = every 10th frame)
        max_frames: cap total frames to avoid memory issues on long videos
        """
        self.frame_interval = frame_interval
        self.max_frames = max_frames

    def extract(self, video_path, save_dir = None):

        cap = cv.VideoCapture(video_path)

        if not cap.isOpened():
            print(f"Could not open video {video_path}")
            return []
        
        frames = []
        frame_count = 0
        saved_count = 0
        
        if save_dir:
            os.makedirs(save_dir, exist_ok = True)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_count % self.frame_interval == 0:
                frame_rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
                frames.append(frame_rgb)
            
                if save_dir:
                    path = os.path.join(save_dir, f"frame_{saved_count:04d}.jpg")
                    cv.imwrite(path, frame)
                
                saved_count += 1

                if saved_count > self.max_frames:
                    break

            frame_count += 1

        cap.release()
        print(f"Extracted {len(frames)} frames from {video_path}")
        return frames
    
    def get_video_info(self, video_path):
        cap = cv.VideoCapture(video_path)
        fps = cap.get(cv.CAP_PROP_FPS)
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        cap.release()

        return {
            "fps" : fps,
            "total_frames"  : total_frames,
            "duration" : duration
        }