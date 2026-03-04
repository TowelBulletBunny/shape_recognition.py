import cv2
import numpy as np
from picamera2 import Picamera2

# --- CAMERA SETUP ---
picam2 = Picamera2()
config = picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
picam2.configure(config)
picam2.start()

def get_shape_name(contour):
    """
    Identifies shape based on number of vertices and geometric properties.
    """
    shape = "Unknown"
    # Calculate perimeter and approximate the shape to a polygon
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
    num_vertices = len(approx)

    # 1. Logic based on number of vertices
    if num_vertices == 3:
        shape = "Triangle"
    
    elif num_vertices == 4:
        # Differentiate between Rectangle and Trapezium
        x, y, w, h = cv2.boundingRect(approx)
        aspect_ratio = float(w) / h
        # Rectangles usually have an aspect ratio != 1, but specific side checks 
        # can differentiate a trapezium (non-parallel/unequal sides)
        shape = "Rectangle/Trapezium"

    elif num_vertices == 5:
        shape = "Pentagon"

    elif num_vertices == 8:
        shape = "Octagon"
        
    elif num_vertices > 8:
        # Check for "Pacman" vs Circle using Circularity
        area = cv2.contourArea(contour)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = float(area) / hull_area
        
        if solidity < 0.9: 
            shape = "Pacman" # Pacman has a "mouth" (low solidity)
        else:
            shape = "Circle"
            
    # Special Check for Cross (usually has 12 vertices)
    if num_vertices == 12:
        shape = "Cross"

    return shape

# --- MAIN LOOP ---
try:
    print("Press 'q' to quit.")
    while True:
        frame = picam2.capture_array()
        # Pre-processing
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        _, thresh = cv2.threshold(blur, 100, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Find Contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) < 1000: # Filter out tiny noise
                continue

            # Identify the shape
            label = get_shape_name(cnt)
            
            # Find center to place text
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])

                # Draw outline and Label
                cv2.drawContours(frame, [cnt], -1, (0, 255, 0), 2)
                cv2.putText(frame, label, (cX - 20, cY), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Shape Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    picam2.stop()
    cv2.destroyAllWindows()
