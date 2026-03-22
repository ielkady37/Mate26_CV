import cv2
import numpy as np

# Load the test image
img = cv2.imread('testg.jpeg')

# Check if image loaded
if img is None:
    print("Error: Image not found!")
    exit()

# Get image dimensions
height, width = img.shape[:2]
print(f"Image size: {width} x {height}")

# Split into left and right halves
left = img[:, :width//2]
right = img[:, width//2:]

print(f"Left size: {left.shape[1]} x {left.shape[0]}")
print(f"Right size: {right.shape[1]} x {right.shape[0]}")
print("Showing images...")

# Show the split images
cv2.imshow('Left - Blue side', left)
cv2.imshow('Right - Red side', right)

print("Press any key on the image window to close")
cv2.waitKey(0)
cv2.destroyAllWindows()
print("Done!")