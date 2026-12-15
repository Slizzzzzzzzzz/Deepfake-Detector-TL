
import cv2

def extract_frames(video_path, sample_rate=30):
    # Open the video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video!")
    # Get video information
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("Video FPS:", fps)
    print("Total Frames:", total_frames)
    print("Video Duration:", total_frames / fps, "seconds")
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # Select frames at regular intervals
        if frame_count % sample_rate == 0:
            # Convert BGR to RGB
            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )
            frames.append(frame_rgb)
        frame_count += 1
    # Release video
    cap.release()
    print("Extracted Frames:", len(frames))
    return frames
