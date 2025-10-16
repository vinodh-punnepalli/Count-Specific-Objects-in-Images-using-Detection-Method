# Check GPU availability
!nvidia-smi

# Install required libraries
!pip install ultralytics torchvision matplotlib numpy

from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Download COCO dataset (2017)
!wget http://images.cocodataset.org/zips/train2017.zip
!wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
!unzip train2017.zip
!unzip annotations_trainval2017.zip

# Robust Object Detection and Counting with YOLOv8
# Fixed version that handles image reading errors

import cv2
import numpy as np
from matplotlib import pyplot as plt
from google.colab import files
from ultralytics import YOLO
import os

def download_yolo_model():
    """Download pretrained YOLOv8 model"""
    model = YOLO("yolov8n.pt")  # Nano version (smallest, fastest)
    return model

def upload_and_verify_image():
    """Upload an image file and verify it can be read"""
    from google.colab import files
    uploaded = files.upload()
    
    for filename in uploaded.keys():
        print(f'Uploaded {filename}')
        try:
            # Verify the image can be read
            img = cv2.imread(filename)
            if img is None:
                raise ValueError("Could not read image file")
            return filename
        except Exception as e:
            print(f"Error reading {filename}: {str(e)}")
            os.remove(filename)  # Remove corrupted file
    return None

def detect_and_count_objects(model, image_path):
    """Run object detection and count objects"""
    try:
        # Read the image with OpenCV
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image at {image_path}")
            
        # Run YOLOv8 inference
        results = model(image_path)
        
        if not results or len(results) == 0:
            raise ValueError("No detection results returned")
            
        # Get detection results
        result = results[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        
        # Count objects
        class_names = model.names
        counts = {}
        
        for box, cls, conf in zip(boxes, classes, confidences):
            class_name = class_names[int(cls)]
            counts[class_name] = counts.get(class_name, 0) + 1
        
        # Draw detections on image
        annotated_image = result.plot()
        
        return annotated_image, counts
        
    except Exception as e:
        print(f"Error during detection: {str(e)}")
        return None, {}

def main():
    print("Setting up YOLOv8 object counter...")
    
    # Step 1: Download YOLO model
    print("Downloading YOLOv8 model...")
    model = download_yolo_model()
    
    # Step 2: Upload your image
    print("\nPlease upload an image file:")
    image_path = upload_and_verify_image()
    
    if not image_path:
        print("\nNo valid image uploaded. Using sample image...")
        # Download a sample image if none uploaded
        !wget https://ultralytics.com/images/bus.jpg -O sample.jpg
        image_path = "sample.jpg"
    
    # Step 3: Detect and count objects
    print("\nDetecting objects in:", image_path)
    result_image, counts = detect_and_count_objects(model, image_path)
    
    if result_image is None:
        print("\nFailed to process image. Please try another file.")
        return
    
    # Step 4: Display results
    print("\nDetection Results:")
    for obj, count in counts.items():
        print(f"{obj}: {count}")
    
    print("\nDisplaying detected image...")
    plt.figure(figsize=(10, 10))
    plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()
