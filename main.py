import cv2
import numpy as np
from PIL import Image
import os
from pathlib import Path


# Import image
image_path = (
    Path(__file__).resolve().parent
    / "dataset"
    / "WarpDoc"
    / "WarpDoc"
    / "images"
    / "0000.jpeg"
)

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")


# Modify scale of image
scale = 0.15

# Calculate new measurements
width = int(image.shape[1] * scale)
height = int(image.shape[0] * scale)

# Modify image
display_image = cv2.resize(image, (width, height))

# Make image greyscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Resize greyscale image
display_gray_image = cv2.resize(
    gray_image, (width, height)
)

# Apply Gaussian blur
blurred_image = cv2.GaussianBlur(
    gray_image, (5, 5), 0
)

# Resize blurred image
display_blurred_image = cv2.resize(
    blurred_image, (width, height)
)

# --------------------------------------------------
# CANNY PARAMETERS
# --------------------------------------------------

# Define Canny threshold combinations
canny_values = [
    (30, 100),
    (50, 150)
]

# Create a morphological kernel
kernel = np.ones((5, 5), dtype=np.uint8)

# Copy original image
contour_image = image.copy()

# Initialize document contour
document_contour = None


# --------------------------------------------------
# EDGE DETECTION AND CONTOUR SEARCH
# --------------------------------------------------

# Test different Canny thresholds
for canny_low, canny_high in canny_values:

    print(f"\nTesting Canny: {canny_low}, {canny_high}")

    # Locate the edges of the paper
    edges = cv2.Canny(
        blurred_image,
        canny_low,
        canny_high
    )

    # Connect nearby edges
    closed_edges = cv2.morphologyEx(
        edges,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Find contours in the edge image
    contours, _ = cv2.findContours(
        closed_edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Sort contours from largest to smallest
    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    # Check if any contours were detected
    if not contours:

        print("No contours detected")

        continue

    # Select the largest contour
    largest_contour = contours[0]

    # Calculate the contour perimeter
    perimeter = cv2.arcLength(
        largest_contour,
        True
    )

    # Approximate the largest contour
    approx = cv2.approxPolyDP(
        largest_contour,
        0.03 * perimeter,
        True
    )

    # Print the number of detected corners
    print("Number of corners:", len(approx))

    # Check if the largest contour has exactly
    # four corners and is convex
    if len(approx) == 4 and cv2.isContourConvex(approx):

        document_contour = approx

        print(f"Successful Canny: {canny_low}, {canny_high}")

        # Stop testing Canny values
        break

    else:

        print("Largest contour is not a valid quadrilateral")
        print("Trying next Canny parameters")


# --------------------------------------------------
# DRAW DOCUMENT CONTOUR
# --------------------------------------------------

# Check if a valid document contour was found
if document_contour is not None:

    cv2.drawContours(
        contour_image,
        [document_contour],
        -1,
        (0, 255, 0),
        10
    )

    print("\nFour corners detected")
    print(document_contour)

else:

    print("\nNo valid document contour found")


# --------------------------------------------------
# RESIZE IMAGES FOR DISPLAY
# --------------------------------------------------

# Resize edge detection image
display_edges = cv2.resize(
    edges,
    (width, height)
)

# Resize closed edges
display_closed_edges = cv2.resize(
    closed_edges,
    (width, height)
)

# Resize contour image
display_contour_image = cv2.resize(
    contour_image,
    (width, height)
)


# --------------------------------------------------
# PERSPECTIVE TRANSFORMATION AND PDF EXPORT
# --------------------------------------------------

if document_contour is None:
    raise ValueError("No valid document contour found")

# Extract the four corner points
points = document_contour.reshape(4, 2).astype("float32")

# Sort the points
points = points[np.argsort(points[:, 1])]

# Separate upper and lower corners
top = points[:2]
bottom = points[2:]

# Sort each pair from left to right
top = top[np.argsort(top[:, 0])]
bottom = bottom[np.argsort(bottom[:, 0])]

# Store corners in the required order
top_left = top[0]
top_right = top[1]
bottom_left = bottom[0]
bottom_right = bottom[1]

source_points = np.array(
    [top_left, top_right, bottom_right, bottom_left],
    dtype="float32"
)

# Define output dimensions
output_width = 800
output_height = 1100

# Define destination coordinates
destination_points = np.array([
    [0, 0],
    [output_width - 1, 0],
    [output_width - 1, output_height - 1],
    [0, output_height - 1]
], dtype="float32")

# Calculate perspective transformation matrix
matrix = cv2.getPerspectiveTransform(
    source_points,
    destination_points
)

# Apply perspective transformation
scanned_image = cv2.warpPerspective(
    image,
    matrix,
    (output_width, output_height)
)

# Convert OpenCV image from BGR to RGB
rgb_image = cv2.cvtColor(
    scanned_image,
    cv2.COLOR_BGR2RGB
)

# Convert NumPy array to Pillow image
pdf_image = Image.fromarray(rgb_image)

# Save as PDF
pdf_image.save(
    "scanned_document.pdf",
    "PDF",
    resolution=300.0
)

os.startfile("scanned_document.pdf")

# Resize scanned document
display_scanned_document = cv2.resize(
    scanned_image,
    (width, height)
)

# Save corrected image
# cv2.imwrite("scanned_document.jpg", scanned_image)

# --------------------------------------------------
# DISPLAY IMAGES
# --------------------------------------------------

# cv2.imshow("Original image", display_image)
# cv2.imshow("Greyscale image", display_gray_image)
# cv2.imshow("Blurred image", display_blurred_image)

cv2.imshow("Edges", display_edges)
cv2.imshow("Closed edges", display_closed_edges)
cv2.imshow("Largest contour", display_contour_image)
cv2.imshow("Scanned document", display_scanned_document)

# Wait until a key is pressed
cv2.waitKey(0)

# Close all windows
cv2.destroyAllWindows()
