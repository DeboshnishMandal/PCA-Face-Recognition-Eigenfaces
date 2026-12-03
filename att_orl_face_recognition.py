"""
Face Recognition Using Classical PCA (Eigenfaces)
Dataset: AT&T / ORL Database of Faces

"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import json
import urllib.request

# --------------------------- SETTINGS ---------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "att_faces"

# Number of images per person used for training.
# The remaining images are used for testing.
TRAIN_IMAGES_PER_PERSON = 7

# Number of principal components (eigenfaces) retained.
NUM_COMPONENTS = 50

# ----------------------------------------------------------------------


def load_dataset():
    """Load the ORL images and their subject labels."""
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"\nDataset folder not found: {DATA_DIR}\n\n"
            "Create an 'att_faces' folder beside app.py and place the "
            "40 subject folders (s1 to s40) inside it."
        )

    image_vectors = []
    records = []
    expected_shape = None

    subject_folders = sorted(
        [p for p in DATA_DIR.iterdir() if p.is_dir()],
        key=lambda p: int(p.name[1:]) if p.name.lower().startswith("s")
        and p.name[1:].isdigit() else p.name
    )

    if not subject_folders:
        raise FileNotFoundError(
            f"No subject folders found inside {DATA_DIR}. "
            "Expected folders such as s1, s2, ..., s40."
        )

    for subject_folder in subject_folders:
        image_files = sorted(
            subject_folder.glob("*.pgm"),
            key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem
        )

        if not image_files:
            continue

        for image_path in image_files:
            image = Image.open(image_path).convert("L")
            image_array = np.asarray(image, dtype=np.float64)

            if expected_shape is None:
                expected_shape = image_array.shape
            elif image_array.shape != expected_shape:
                raise ValueError(
                    f"Image size mismatch in {image_path}: "
                    f"expected {expected_shape}, got {image_array.shape}"
                )

            image_vectors.append(image_array.flatten())
            records.append({
                "subject": subject_folder.name,
                "image": image_path.name,
                "path": str(image_path)
            })

    if not image_vectors:
        raise FileNotFoundError(
            "No .pgm images were found. Check that the extracted dataset "
            "contains files such as att_faces/s1/1.pgm."
        )

    X = np.asarray(image_vectors, dtype=np.float64)
    metadata = pd.DataFrame(records)

    print("\nDataset loaded successfully.")
    print(f"Number of images : {len(X)}")
    print(f"Number of people : {metadata['subject'].nunique()}")
    print(f"Image dimensions : {expected_shape[1]} x {expected_shape[0]}")
    print(f"Features per image: {X.shape[1]} pixels")

    return X, metadata, expected_shape


def split_train_test(X, metadata):
    """Use the first 7 images of each person for training and the rest for testing."""
    train_indices = []
    test_indices = []

    for subject in metadata["subject"].unique():
        subject_indices = metadata.index[
            metadata["subject"] == subject
        ].tolist()

        # Sort each person's images numerically (1.pgm, 2.pgm, ...).
        subject_indices.sort(
            key=lambda i: int(Path(metadata.loc[i, "image"]).stem)
            if Path(metadata.loc[i, "image"]).stem.isdigit()
            else Path(metadata.loc[i, "image"]).stem
        )

        if len(subject_indices) < 2:
            raise ValueError(
                f"{subject} has fewer than 2 images; cannot create "
                "a train/test split."
            )

        split_point = min(TRAIN_IMAGES_PER_PERSON, len(subject_indices) - 1)
        train_indices.extend(subject_indices[:split_point])
        test_indices.extend(subject_indices[split_point:])

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = metadata.loc[train_indices, "subject"].to_numpy()
    y_test = metadata.loc[test_indices, "subject"].to_numpy()

    print("\nTrain/test split:")
    print(f"Training images: {len(X_train)}")
    print(f"Testing images : {len(X_test)}")

    return X_train, X_test, y_train, y_test, train_indices, test_indices


def perform_pca(X_train, num_components):
    """
    Perform classical PCA using the smaller sample-space covariance matrix.

    If X_train has shape (n_samples, n_pixels), then:
        X_centered has shape (n_samples, n_pixels)
        L = X_centered @ X_centered.T has shape (n_samples, n_samples)

    This avoids creating a very large (n_pixels x n_pixels) covariance matrix.
    """
    # Step 1: Calculate the mean face using training images only.
    mean_face = np.mean(X_train, axis=0)

    # Step 2: Mean-centre the training data.
    X_centered = X_train - mean_face

    # Step 3: Calculate sample-space covariance matrix.
    covariance_small = (X_centered @ X_centered.T) / (len(X_train) - 1)

    # Step 4: Eigenvalue decomposition.
    eigenvalues, eigenvectors_small = np.linalg.eigh(covariance_small)

    # Step 5: Sort eigenvalues and eigenvectors in descending order.
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors_small = eigenvectors_small[:, order]

    # Remove tiny/zero eigenvalues to avoid invalid eigenfaces.
    positive = eigenvalues > 1e-10
    eigenvalues = eigenvalues[positive]
    eigenvectors_small = eigenvectors_small[:, positive]

    # Step 6: Convert sample-space eigenvectors into pixel-space eigenfaces.
    eigenfaces = X_centered.T @ eigenvectors_small

    # Normalize each eigenface to unit length.
    norms = np.linalg.norm(eigenfaces, axis=0)
    eigenfaces = eigenfaces / np.maximum(norms, 1e-12)

    # Keep the full available eigenface basis so that the web-image demo can
    # compare reconstructions using 50, 100 and 200 components. The main
    # recognition model will still use NUM_COMPONENTS (50) in main().
    total_variance = np.sum(eigenvalues)
    explained_variance_ratio = eigenvalues / total_variance
    cumulative_variance = np.cumsum(eigenvalues) / total_variance

    k = min(num_components, eigenfaces.shape[1])
    print(f"\nPCA basis calculated with {eigenfaces.shape[1]} available components.")
    print(f"Main recognition model uses {k} components.")
    print(f"Variance explained by {k} components: "
          f"{cumulative_variance[k - 1] * 100:.2f}%")

    return mean_face, eigenfaces, explained_variance_ratio, cumulative_variance


def project_data(X, mean_face, eigenfaces):
    """Project face images into the lower-dimensional PCA space."""
    X_centered = X - mean_face
    return X_centered @ eigenfaces


def nearest_neighbor(train_features, y_train, test_features):
    """Classify each test image using Euclidean nearest-neighbour matching."""
    predictions = []

    for test_vector in test_features:
        distances = np.linalg.norm(
            train_features - test_vector, axis=1
        )
        nearest_index = np.argmin(distances)
        predictions.append(y_train[nearest_index])

    return np.asarray(predictions)


def show_results(X, metadata, image_shape, mean_face, eigenfaces,
                 explained_variance_ratio, cumulative_variance,
                 y_test, predictions, test_indices):
    """Display sample faces, eigenfaces, variance and recognition results."""
    height, width = image_shape

    # 1. Sample images from the dataset.
    sample_count = min(10, len(X))
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("Sample Images from the AT&T / ORL Dataset")
    for i, ax in enumerate(axes.flat):
        ax.imshow(X[i].reshape(height, width), cmap="gray")
        ax.set_title(metadata.iloc[i]["subject"])
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # 2. Mean face.
    plt.figure(figsize=(4, 5))
    plt.imshow(mean_face.reshape(height, width), cmap="gray")
    plt.title("Mean Face")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    # 3. Eigenfaces.
    eigenface_count = min(10, eigenfaces.shape[1])
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    fig.suptitle("First 10 Eigenfaces")
    for i, ax in enumerate(axes.flat):
        if i < eigenface_count:
            ax.imshow(eigenfaces[:, i].reshape(height, width), cmap="gray")
            ax.set_title(f"Eigenface {i + 1}")
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    # 4. Explained variance.
    plt.figure(figsize=(9, 5))
    component_numbers = np.arange(1, len(cumulative_variance) + 1)
    plt.plot(component_numbers, cumulative_variance * 100, marker=".")
    plt.xlabel("Number of Principal Components")
    plt.ylabel("Cumulative Explained Variance (%)")
    plt.title("PCA Explained Variance")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 5. Recognition accuracy.
    correct = int(np.sum(y_test == predictions))
    total = len(y_test)
    accuracy = (correct / total) * 100 if total else 0

    plt.figure(figsize=(6, 4))
    plt.bar(["Correct", "Incorrect"], [correct, total - correct])
    plt.ylabel("Number of test images")
    plt.title(f"Recognition Results — Accuracy: {accuracy:.2f}%")
    plt.tight_layout()
    plt.show()

    # 6. Display a few test predictions.
    display_count = min(10, len(test_indices))
    fig, axes = plt.subplots(2, 5, figsize=(13, 6))
    fig.suptitle("Test Images: Actual vs Predicted Subject")

    for i, ax in enumerate(axes.flat):
        if i < display_count:
            original_index = test_indices[i]
            ax.imshow(X[original_index].reshape(height, width), cmap="gray")
            actual = y_test[i]
            predicted = predictions[i]
            ax.set_title(
                f"Actual: {actual}\nPredicted: {predicted}",
                color="green" if actual == predicted else "red",
                fontsize=9
            )
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    return accuracy, correct, total



def download_random_face():
    """Download a random portrait from Random User Generator."""
    from io import BytesIO
    api = "https://randomuser.me/api/?inc=picture&noinfo=1"
    req = urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as response:
        data = json.loads(response.read().decode("utf-8"))
    url = data["results"][0]["picture"]["large"]
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as response:
        image_bytes = response.read()
    return Image.open(BytesIO(image_bytes)).convert("RGB"), url


def demonstrate_random_web_image(mean_face, all_eigenfaces, image_shape,
                                 cumulative_variance):
    """Show separate PCA reconstructions and retained variance for n=50/100/200."""
    print("\n" + "=" * 60)
    print("RANDOM WEB IMAGE: PCA RECONSTRUCTION COMPARISON")
    print("=" * 60)

    try:
        original, source_url = download_random_face()
    except Exception as exc:
        print("Could not download a random portrait. Check your internet connection.")
        print("Details:", exc)
        return

    height, width = image_shape
    prepared = ImageOps.fit(
        original.convert("L"), (width, height),
        method=Image.Resampling.LANCZOS
    )
    pixel_array = np.asarray(prepared, dtype=np.float64)
    raw_features = pixel_array.flatten()

    # The available number of components is limited by the rank of the
    # training data. Use only values that actually exist in this PCA model.
    requested_counts = [50, 100, 200]
    usable_counts = [n for n in requested_counts if n <= all_eigenfaces.shape[1]]
    if not usable_counts:
        print(f"Not enough available components. Available: {all_eigenfaces.shape[1]}")
        return

    print(f"Original web image          : {original.width} x {original.height}")
    print(f"PCA input image              : {width} x {height}")
    print(f"Pixel features before PCA    : {raw_features.size}")
    print(f"Available PCA components     : {all_eigenfaces.shape[1]}")
    print("\nRetained variance and feature dimensions:")

    reconstructions = []
    variance_values = []
    for n in usable_counts:
        basis = all_eigenfaces[:, :n]
        coefficients = (raw_features - mean_face) @ basis
        reconstruction = mean_face + coefficients @ basis.T
        reconstruction = np.clip(reconstruction.reshape(height, width), 0, 255)
        variance_pct = cumulative_variance[n - 1] * 100
        reconstructions.append(reconstruction)
        variance_values.append(variance_pct)
        print(f"n={n:3d}: {n:3d} PCA features, {variance_pct:.2f}% cumulative variance")

    print("\nNote: the PCA output is a coefficient vector. The displayed image is its reconstruction.")
    print("Source:", source_url)

    # Dedicated figure: show only the reconstructed face at each component count.
    fig, axes = plt.subplots(1, len(usable_counts), figsize=(5 * len(usable_counts), 5))
    if len(usable_counts) == 1:
        axes = [axes]
    for ax, n, reconstruction, variance_pct in zip(
            axes, usable_counts, reconstructions, variance_values):
        ax.imshow(reconstruction, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"PCA reconstruction\nn = {n} components\nVariance retained: {variance_pct:.2f}%")
        ax.axis("off")
    fig.suptitle("Reconstruction Quality as PCA Components Increase", fontsize=14)
    plt.tight_layout()
    plt.show()

    # Separate figure: cumulative explained variance at n=50, 100 and 200.
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([str(n) for n in usable_counts], variance_values)
    ax.set_xlabel("Number of principal components (n)")
    ax.set_ylabel("Cumulative explained variance (%)")
    ax.set_title("Variance Retained at Different PCA Dimensions")
    ax.set_ylim(0, 100)
    ax.bar_label(bars, labels=[f"{v:.2f}%" for v in variance_values], padding=4)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.show()

    # Display raw pixel feature count versus the reduced PCA feature counts.
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["Before PCA"] + [f"After PCA\nn={n}" for n in usable_counts]
    counts = [raw_features.size] + usable_counts
    bars = ax.bar(labels, counts)
    ax.set_ylabel("Number of numerical features")
    ax.set_title("Pixel Feature Reduction")
    ax.bar_label(bars, padding=4)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.show()


def main():
    print("=" * 60)
    print("FACE RECOGNITION USING CLASSICAL PCA")
    print("AT&T / ORL REAL FACE DATASET")
    print("=" * 60)

    # Load images.
    X, metadata, image_shape = load_dataset()

    # Split images into training and testing sets.
    X_train, X_test, y_train, y_test, train_indices, test_indices = (
        split_train_test(X, metadata)
    )

    # Perform PCA on training data only.
    mean_face, all_eigenfaces, explained_variance_ratio, cumulative_variance = (
        perform_pca(X_train, NUM_COMPONENTS)
    )

    # Preserve the original 50-component recognition experiment.
    eigenfaces = all_eigenfaces[:, :min(NUM_COMPONENTS, all_eigenfaces.shape[1])]

    # Project training and test images into the 50-dimensional PCA space.
    train_features = project_data(X_train, mean_face, eigenfaces)
    test_features = project_data(X_test, mean_face, eigenfaces)

    # Recognize test faces using nearest neighbour.
    predictions = nearest_neighbor(
        train_features, y_train, test_features
    )

    # Calculate accuracy.
    accuracy, correct, total = show_results(
        X, metadata, image_shape, mean_face, eigenfaces,
        explained_variance_ratio, cumulative_variance,
        y_test, predictions, test_indices
    )

    # Save prediction results using Pandas.
    results = pd.DataFrame({
        "Actual Subject": y_test,
        "Predicted Subject": predictions,
        "Correct": y_test == predictions
    })
    results.to_csv(BASE_DIR / "recognition_results.csv", index=False)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Correct predictions : {correct}")
    print(f"Incorrect predictions: {total - correct}")
    print(f"Total test images    : {total}")
    print(f"Recognition accuracy: {accuracy:.2f}%")
    print("\nDetailed predictions saved to recognition_results.csv")

    # Demonstrate PCA on a new random portrait downloaded from the web.
    demonstrate_random_web_image(mean_face, all_eigenfaces, image_shape, cumulative_variance)
    print("=" * 60)


if __name__ == "__main__":
    main()
