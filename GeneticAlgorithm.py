#Genetic Algorithm

import cv2
import matplotlib.pyplot as plt

filename = list(uploaded.keys())[0]

image = cv2.imread(filename)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Threshold
_, mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Foreground
foreground = cv2.bitwise_and(image, image, mask=mask)

# Background
background_mask = cv2.bitwise_not(mask)
background = cv2.bitwise_and(image, image, mask=background_mask)

# Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
foreground = cv2.cvtColor(foreground, cv2.COLOR_BGR2RGB)
background = cv2.cvtColor(background, cv2.COLOR_BGR2RGB)

# Display
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(image)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(foreground)
plt.title("Foreground")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(background)
plt.title("Background")
plt.axis("off")

plt.show()