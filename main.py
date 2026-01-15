import cv2
import torch
import numpy as np
from ultralytics import YOLO
from facenet_pytorch import MTCNN
import time
import os

class HumanDetectorSystem:
    def __init__(self, config):
        """
        Initialize the detection system with configuration options.
        
        Args:
            config (dict): System parameters.
        """
        # Configuration
        self.config = config
        self.capture_source = config.get("capture_source", 0)
        self.save_output = config.get("save_output", False)
        self.output_path = config.get("output_path", "output.avi")
        self.display = config.get("display", True)

        # Device
        self.device = 'cuda' if torch.cuda.is_available() and config.get("use_gpu", True) else 'cpu'
        print(f"Initializing on device: {self.device}")

        # Load models
        print("Loading YOLOv8...")
        self.yolo_model = YOLO(config.get("yolo_model", 'yolov8n.pt'))
        self.yolo_model.to(self.device)

        print("Loading MTCNN...")
        self.mtcnn_model = MTCNN(
            keep_all=True,
            device=self.device,
            min_face_size=config.get("min_face_size", 40),
            thresholds=config.get("mtcnn_thresholds", [0.6, 0.7, 0.7])
        )

        # Initialize capture
        self.cap = cv2.VideoCapture(self.capture_source)
        if not self.cap.isOpened():
            raise ValueError(f"Error: Unable to open video source: {self.capture_source}")

        # For saving output
        if self.save_output:
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self.out = cv2.VideoWriter(self.output_path, fourcc, fps, (width, height))

        # Colors
        self.COLOR_PERSON = (0, 255, 0)  # Green
        self.COLOR_FACE = (255, 0, 0)    # Blue

    def detect_persons_yolo(self, frame):
        """
        Detect people in an image using YOLOv8.
        """
        results = self.yolo_model.predict(
            source=frame,
            classes=[0],  # "person" class
            conf=self.config.get("yolo_conf", 0.5),
            verbose=False,
            device=self.device,
            half=self.config.get("use_half_precision", False)
        )
        persons = []
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    conf = box.conf[0].cpu().numpy()
                    persons.append((x1, y1, x2, y2, conf))
        return persons

    def detect_faces_mtcnn(self, frame):
        """
        Detect faces in an image using MTCNN.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes, _ = self.mtcnn_model.detect(frame_rgb)
        faces = []
        if boxes is not None:
            for box in boxes:
                x1, y1, x2, y2 = box.astype(int)
                faces.append((x1, y1, x2, y2))
        return faces

    def annotate_frame(self, frame, persons, faces):
        """
        Add rectangles and labels to the image.
        """
        # Draw persons
        for (x1, y1, x2, y2, conf) in persons:
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.COLOR_PERSON, 2)
            cv2.putText(frame, f"Person: {conf:.2f}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_PERSON, 2)

        # Draw faces
        for (x1, y1, x2, y2) in faces:
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.COLOR_FACE, 2)
            cv2.putText(frame, "Face", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLOR_FACE, 2)

        return frame

    def run(self):
        """
        Main video processing loop.
        """
        print("Starting video stream. Press 'q' to quit.")
        prev_time = time.time()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            # Detection
            persons = self.detect_persons_yolo(frame)
            faces = self.detect_faces_mtcnn(frame)

            # Annotation
            annotated_frame = self.annotate_frame(frame, persons, faces)

            # Calculate FPS
            curr_time = time.time()
            fps = 1 / (curr_time - prev_time)
            prev_time = curr_time
            cv2.putText(annotated_frame, f"FPS: {int(fps)}", (20, 70),
                       cv2.FONT_HERSHEY_PLAIN, 3, (0, 0, 255), 3)

            # Display or save
            if self.display:
                cv2.imshow('Person Detection (YOLOv8) & Face Detection (MTCNN)', annotated_frame)

            if self.save_output:
                self.out.write(annotated_frame)

            # Quit
            if self.display and cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup
        self.cap.release()
        if self.save_output:
            self.out.release()
        if self.display:
            cv2.destroyAllWindows()

    def process_image(self, image_path):
        """
        Detect people and faces in a static image.
        """
        frame = cv2.imread(image_path)
        if frame is None:
            raise FileNotFoundError(f"Error: Unable to load image: {image_path}")

        persons = self.detect_persons_yolo(frame)
        faces = self.detect_faces_mtcnn(frame)
        annotated_frame = self.annotate_frame(frame, persons, faces)

        output_path = self.config.get("output_image_path", "output_image.jpg")
        cv2.imwrite(output_path, annotated_frame)
        print(f"Image saved: {output_path}")


if __name__ == "__main__":
    # === System configuration ===
    config = {
        "capture_source": 0,  # 0 for webcam, 'video.mp4' for video file
        "yolo_model": "yolov8n.pt",  # or 'yolov8m.pt' for higher accuracy
        "yolo_conf": 0.5,
        "min_face_size": 40,
        "mtcnn_thresholds": [0.6, 0.7, 0.7],
        "use_gpu": True,
        "use_half_precision": False,
        "save_output": False,  # Save video?
        "output_path": "output.avi",
        "display": True,  # Display video?
    }

    # === Run real-time detection ===
    system = HumanDetectorSystem(config)
    system.run()

    # === OR: Process a static image ===
    # config["capture_source"] = "image_test.jpg"
    # config["display"] = False
    # system = HumanDetectorSystem(config)
    # system.process_image(config["capture_source"])