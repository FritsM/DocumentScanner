import cv2
import numpy as np
from PIL import Image
import os

#import image
image = cv2.imread("test_document.jpg")

#modify scale of image
scale = 0.25

#calculate new mesurements
width = int(image.shape[1] * scale)
height = int(image.shape[0] * scale)

#modify image
display_image = cv2.resize(image, (width, height))

#make image greyscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

#resize greyscale image
display_gray_image = cv2.resize(gray_image, (width, height))

#Applying Gaussian blur
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

#modify blurred image
display_blurred_image = cv2.resize(blurred_image, (width, height))

#locate the edges of te paper
edges = cv2.Canny(blurred_image, 50, 150)

#modify edge detection
display_edges = cv2.resize(edges, (width, height))

# Create a morphological kernel
kernel = np.ones((5, 5), dtype=np.uint8)

# Connect nearby edges
closed_edges = cv2.morphologyEx(
    edges,
    cv2.MORPH_CLOSE,
    kernel
)

#find contours in the edge image
contours, _ = cv2.findContours(
    closed_edges, 
    cv2.RETR_EXTERNAL, 
    cv2.CHAIN_APPROX_SIMPLE
)

#sort contours from largest to smallest
contours = sorted(
    contours,
    key=cv2.contourArea,
    reverse=True
)

#copy original of image
contour_image = image.copy()

#draw a frame around the biggesr contour
if contours:

    # Select the largest contour
    largest_contour = contours[0]

    # Calculate the contour perimeter
    perimeter = cv2.arcLength(largest_contour, True)

    # Approximate the contour
    approx = cv2.approxPolyDP(
        largest_contour,
        0.02 * perimeter,
        True
    )

    cv2.drawContours(
        contour_image,
        [approx],
        -1,
        (0, 255, 0),
        10
    )

    print("Number of corners:", len(approx))

#resize contour
display_contour_image = cv2.resize(
    contour_image,
    (width, height)
)

display_closed_edges = cv2.resize(
    closed_edges,
    (width, height)
)

#make sure that there is four corners present
if len(approx) == 4:
    print("Four corners detected")
    print(approx)

#Extract the four corner points
points = approx.reshape(4, 2).astype("float32")

#Sort the points
points = points[np.argsort(points[:, 1])]

#Separate upper and lower corners
top = points[:2]
bottom = points[2:]

#Sort each pair from left to right
top = top[np.argsort(top[:, 0])]
bottom = bottom[np.argsort(bottom[:, 0])]

#Store corners in the required order
top_left = top[0]
top_right = top[1]
bottom_left = bottom[0]
bottom_right = bottom[1]

source_points = np.array(
    [top_left, top_right, bottom_right, bottom_left],
    dtype="float32"
)

#Define output dimesions
output_width = 800
output_height = 1100

#Define destination coordinates
destination_points = np.array([
    [0, 0],
    [output_width - 1, 0],
    [output_width - 1, output_height - 1],
    [0, output_height - 1]
], dtype="float32")

#Calculate perspective transformation matrix
matrix = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

#Apply perspective transformation
scanned_image = cv2.warpPerspective(
    image,
    matrix,
    (output_width, output_height)
)

#Convert OpenCV image from BGR to RGB
rgb_image = cv2.cvtColor(scanned_image, cv2.COLOR_BGR2RGB)

#Convert NumPy array to Pillow image
pdf_image = Image.fromarray(rgb_image)

#Save as PDF
pdf_image.save("scanned_document.pdf", "PDF", resolution=300.0)

os.startfile("scanned_document.pdf")

#Display corrected image 
cv2.imshow("Scanned Document", scanned_image)

#Save corrected image
cv2.imwrite("scanned_document.jpg", scanned_image)

#display images
'''
cv2.imshow("Original image", display_image)
cv2.imshow("Greyscale image", display_gray_image)
cv2.imshow("Blurred image", display_blurred_image)
cv2.imshow("Edges", display_edges)
'''
cv2.imshow("Largest contour", display_contour_image)
#cv2.imshow("Closed edges", display_closed_edges)

# Wait until a key is pressed
cv2.waitKey(0)

# Close all windows
cv2.destroyAllWindows()
