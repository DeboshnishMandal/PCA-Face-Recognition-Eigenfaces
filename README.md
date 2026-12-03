# Face Recognition Using Principal Component Analysis (PCA)

A face recognition project implementing **Classical Principal Component Analysis (PCA)** using the Eigenfaces approach. The system transforms high-dimensional grayscale face images into a compact mathematical representation and performs identity recognition using nearest-neighbour classification.

## Project Overview

A grayscale face image of size 92 × 112 contains 10,304 pixel features. Directly comparing these high-dimensional representations can be computationally expensive.

This project applies PCA to reduce dimensionality, extract meaningful facial variation patterns, and represent images in a lower-dimensional Eigenface space.

The resulting representations are compared using Euclidean distance to predict the identity of an input face.

## Dataset

**AT&T / ORL Face Database**

- 400 grayscale face images
- 40 different subjects
- 10 images per subject
- Image resolution: 92 × 112 pixels
- PGM image format

## Methodology

1. Load and preprocess grayscale face images.
2. Flatten each image into a 10,304-dimensional feature vector.
3. Construct the pixel-feature matrix and subject labels.
4. Calculate the mean face and center the training data.
5. Construct the sample-space covariance matrix.
6. Perform eigenvalue decomposition.
7. Generate and normalize Eigenfaces.
8. Project training and test images into PCA space.
9. Perform nearest-neighbour classification using Euclidean distance.
10. Evaluate recognition accuracy and visualize results.

## Technical Implementation

- **PCA:** Classical covariance-based Principal Component Analysis.
- **Eigenfaces:** Principal components reshaped into facial patterns.
- **Dimensionality Reduction:** Retains up to 50 principal components in the recognition implementation.
- **Classification:** Euclidean nearest-neighbour matching.
- **Evaluation:** Held-out test images and recognition accuracy.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Classical Linear Algebra
- Eigenvalue Decomposition

## Experimental Results

The supplied experimental run achieved:

| Metric | Result |
|---|---:|
| Total test images | 40 |
| Correct predictions | 32 |
| Incorrect predictions | 8 |
| Recognition accuracy | 80.00% |
| Variance retained (50 PCs) | 85.94% |
| Variance retained (100 PCs) | 95.23% |

These are observed results from the documented execution, not guaranteed performance across different data splits.

## Visualizations

The project generates:

- Sample face images from the ORL dataset
- Mean face visualization
- Eigenface visualizations
- Cumulative explained-variance plot
- Recognition accuracy chart
- Actual versus predicted identity comparisons
- PCA reconstruction comparisons
- Pixel-feature dimensionality reduction chart

## Limitations

- Classical PCA is sensitive to lighting, pose, facial expression, and image alignment.
- Euclidean nearest-neighbour classification is relatively simple.
- The ORL dataset is small compared with modern face-recognition datasets.
- Performance on a controlled dataset does not establish real-world biometric reliability.

## Future Scope

- Experiment with different numbers of principal components.
- Compare alternative train/test splits.
- Evaluate other classification algorithms.
- Test on larger and more diverse face datasets.
- Explore more advanced face-recognition approaches.

## Conclusion

This project demonstrates how classical PCA transforms high-dimensional facial images into a lower-dimensional Eigenface representation, enabling computationally simpler face recognition through distance-based classification.

**From pixels to identity — using the mathematics of PCA.**
