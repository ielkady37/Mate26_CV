import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load your stereo image
img = cv2.imread('testg.jpeg')

# Split into left and right
height, width = img.shape[:2]
left = img[:, :width//2]
right = img[:, width//2:]

# Crop to same size
h = min(left.shape[0], right.shape[0])
w = min(left.shape[1], right.shape[1])
left = left[:h, :w]
right = right[:h, :w]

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
disparity = stereo.compute(right_gray, left_gray).astype(np.float32) / 16.0

# Fix invalid values
disparity[disparity < 0] = 0

# Show just the disparity map clearly
plt.figure(figsize=(12, 6))

plt.subplot(121)
plt.imshow(cv2.cvtColor(left, cv2.COLOR_BGR2RGB))
plt.title('Left Image')
plt.axis('off')

plt.subplot(122)
plt.imshow(disparity, cmap='jet')
plt.colorbar(label='Disparity (pixels)')
plt.title('Disparity Map\n(Red/Yellow = Branch = Close)\n(Blue = Far)')
plt.axis('off')

plt.tight_layout()
plt.show()

print(f"Branch (high disparity) area: {(disparity > 50).sum()} pixels")
print(f"Far (low disparity) area: {(disparity < 10).sum()} pixels")