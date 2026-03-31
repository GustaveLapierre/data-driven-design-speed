import cv2
import numpy as np
import sys

# Load image
image_path = sys.argv[1] if len(sys.argv) > 1 else "beyblade.png"
img = cv2.imread(image_path)
if img is None:
    print(f"Error: could not load image '{image_path}'")
    sys.exit(1)

hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# Orange color range in HSV
lower_orange = np.array([10, 100, 150])
upper_orange = np.array([25, 255, 255])
mask = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, lower_orange, upper_orange)

# Clean up noise
kernel = np.ones((5, 5), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

# Find contours
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Filter for circular contours and sort by area (largest first)
circles = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 100:
        continue
    perimeter = cv2.arcLength(cnt, True)
    if perimeter == 0:
        continue
    circularity = 4 * np.pi * area / (perimeter ** 2)
    if circularity > 0.5:
        (x, y), radius = cv2.minEnclosingCircle(cnt)
        circles.append((int(x), int(y), int(radius), area, circularity))

# Sort by area descending and keep top 2
circles.sort(key=lambda c: c[3], reverse=True)
circles = circles[:2]

# Draw results
output = img.copy()
for i, (x, y, r, area, circ) in enumerate(circles):
    cv2.circle(output, (x, y), r, (0, 255, 0), 2)
    cv2.circle(output, (x, y), 3, (0, 255, 0), -1)
    label = f"Circle {i+1}: ({x}, {y}) r={r}"
    cv2.putText(output, label, (x - r, y - r - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    print(f"Circle {i+1}: center=({x}, {y}), radius={r}, area={area:.0f}, circularity={circ:.2f}")

if not circles:
    print("No orange circles detected.")

# Save result
output_path = "detected_circles.png"
cv2.imwrite(output_path, output)
print(f"\nResult saved to {output_path}")
