import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load your stereo image
img = cv2.imread('testg.jpeg')

# Check if image loaded
if img is None:
    print("Error: Image not found!")
    exit()

# Get dimensions
height, width = img.shape[:2]
print(f"Original image size: {width} x {height}")

# Split into left and right
left = img[:, :width//2]
right = img[:, width//2:]

print(f"Left size: {left.shape[1]} x {left.shape[0]}")
print(f"Right size: {right.shape[1]} x {right.shape[0]}")

# Make sure both are same size (crop to smallest if needed)
h = min(left.shape[0], right.shape[0])
w = min(left.shape[1], right.shape[1])

left = left[:h, :w]
right = right[:h, :w]

print(f"After cropping - Both images: {w} x {h}")

# Convert to grayscale
left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

# Create stereo matcher
stereo = cv2.StereoSGBM_create(
    minDisparity=0,
    numDisparities=128,
    blockSize=11
)

# Compute disparity map
disparity = stereo.compute(left_gray, right_gray).astype(np.float32) / 16.0

# Normalize for better visualization
disparity_normalized = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
disparity_normalized = disparity_normalized.astype(np.uint8)

# Show results
plt.figure(figsize=(15, 5))

plt.subplot(131)
plt.imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
plt.title('Left Image')
plt.axis('off')

plt.subplot(132)
plt.imshow(cv2.cvtColor(right, cv2.COLOR_BGR2RGB))
plt.title('Right Image')
plt.axis('off')

plt.subplot(133)
plt.imshow(disparity_normalized, cmap='jet')
plt.title('Disparity Map (red = close, blue = far)')
plt.axis('off')

plt.tight_layout()
plt.show()

# Print some info
print(f"Disparity range: min={disparity.min():.2f}, max={disparity.max():.2f}")