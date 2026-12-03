"""Face Recognition using Classical PCA with a SYNTHETIC dataset.

No external dataset is required. The program creates 40 artificial
face-like identities with 10 variations each, then performs classical
covariance-based PCA and nearest-neighbour recognition.

Install: pip install numpy pandas matplotlib
Run:     python app_face_synthetic.py

Note: These are generated patterns, not photographs of real people.
Accuracy applies only to this synthetic experiment.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ------------------------- SETTINGS -------------------------
SEED = 42
PEOPLE = 40
IMAGES_PER_PERSON = 10
TRAIN_PER_PERSON = 7
N_COMPONENTS = 50
HEIGHT, WIDTH = 112, 92


def add_ellipse(img, xx, yy, cx, cy, rx, ry, amount):
    """Add a soft elliptical intensity pattern to an image."""
    d = ((xx - cx) / max(rx, 0.1)) ** 2 + ((yy - cy) / max(ry, 0.1)) ** 2
    img += amount * np.exp(-2.0 * d)


def make_identity(rng):
    """Create stable visual parameters for one artificial identity."""
    return {
        "face_w": rng.uniform(22, 28),
        "face_h": rng.uniform(34, 41),
        "eye_gap": rng.uniform(10, 15),
        "eye_size": rng.uniform(2.5, 4.0),
        "eye_y": rng.uniform(49, 54),
        "nose_w": rng.uniform(1.4, 3.0),
        "mouth_w": rng.uniform(7, 12),
        "mouth_y": rng.uniform(75, 81),
        "smile": rng.uniform(-1.5, 1.5),
        "hair_y": rng.uniform(23, 34),
        "skin": rng.uniform(0.58, 0.78),
        "hair": rng.uniform(0.04, 0.20),
        "glasses": bool(rng.integers(0, 2)),
        "brow_angle": rng.uniform(-0.12, 0.12),
    }


def make_face(p, rng):
    """Render one grayscale synthetic face-like image."""
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    dx, dy = rng.uniform(-1.5, 1.5, size=2)
    cx, cy = WIDTH / 2 + dx, 59 + dy
    img = np.full((HEIGHT, WIDTH), 0.10, dtype=float)

    # Head, hair and ears.
    add_ellipse(img, xx, yy, cx, cy, p["face_w"], p["face_h"], p["skin"])
    add_ellipse(img, xx, yy, cx, p["hair_y"] + dy, p["face_w"] * 1.04, 18, p["hair"])
    add_ellipse(img, xx, yy, cx - p["face_w"], cy + 1, 4, 8, p["skin"] * .75)
    add_ellipse(img, xx, yy, cx + p["face_w"], cy + 1, 4, 8, p["skin"] * .75)

    # Eyes, pupils and eyebrows.
    eye_y = p["eye_y"] + dy
    for ex in (cx - p["eye_gap"], cx + p["eye_gap"]):
        r = p["eye_size"]
        add_ellipse(img, xx, yy, ex, eye_y, r * 1.6, r * 1.15, -.30)
        add_ellipse(img, xx, yy, ex, eye_y, r, r * .65, .24)
        add_ellipse(img, xx, yy, ex, eye_y, r * .40, r * .55, -.45)
        brow_x = xx - ex
        brow_line = eye_y - 5 + p["brow_angle"] * brow_x
        brow = np.exp(-((yy - brow_line) / 1.0) ** 2) * np.exp(-(brow_x / (p["eye_gap"] * .65)) ** 4)
        img -= .16 * brow

    # Nose.
    add_ellipse(img, xx, yy, cx, 63 + dy, p["nose_w"], 10, -.11)
    add_ellipse(img, xx, yy, cx, 70 + dy, p["nose_w"] * 1.8, 2.2, -.10)

    # Mouth with small per-image expression variation.
    mouth_y = p["mouth_y"] + dy
    nx = (xx - cx) / p["mouth_w"]
    smile = p["smile"] + rng.uniform(-.35, .35)
    curve = mouth_y + smile * (1 - np.clip(nx, -1, 1) ** 2)
    mouth = np.exp(-((yy - curve) / 1.25) ** 2) * np.exp(-(nx / .95) ** 6)
    img -= .34 * mouth

    # Optional glasses, fixed for each identity.
    if p["glasses"]:
        for ex in (cx - p["eye_gap"], cx + p["eye_gap"]):
            frame = ((np.abs(xx - ex) > p["eye_size"] * 1.25) &
                     (np.abs(xx - ex) < p["eye_size"] * 1.65) &
                     (np.abs(yy - eye_y) < p["eye_size"] * 1.45))
            img[frame] -= .12
        bridge = (np.abs(yy - eye_y) < .65) & (np.abs(xx - cx) < 4)
        img[bridge] -= .10

    # Small illumination and noise changes between images.
    img += rng.uniform(-.045, .045) + .025 * ((xx - cx) / WIDTH)
    img += rng.normal(0, .012, size=img.shape)
    return np.clip(img, 0, 1)


def generate_dataset():
    """Generate image matrix X and a Pandas DataFrame of labels."""
    rng = np.random.default_rng(SEED)
    images, rows, sample_faces = [], [], []
    for person in range(1, PEOPLE + 1):
        params = make_identity(rng)
        label = f"Person_{person:02d}"
        for image_number in range(1, IMAGES_PER_PERSON + 1):
            face = make_face(params, rng)
            images.append(face.flatten())
            rows.append({"subject": label, "image_number": image_number, "source": "synthetic"})
            if person <= 10 and image_number == 1:
                sample_faces.append((label, face))
    return np.vstack(images), pd.DataFrame(rows), sample_faces


def split_data(metadata):
    """First 7 images/person train the model; last 3 test it."""
    train, test = [], []
    for subject in metadata["subject"].unique():
        ids = metadata.index[metadata["subject"] == subject].tolist()
        ids.sort(key=lambda i: metadata.loc[i, "image_number"])
        train.extend(ids[:TRAIN_PER_PERSON])
        test.extend(ids[TRAIN_PER_PERSON:])
    return np.array(train), np.array(test)


def classical_pca(X_train, k):
    """Classical covariance PCA via the equivalent smaller sample covariance."""
    mean_face = X_train.mean(axis=0)
    Xc = X_train - mean_face

    # Instead of a 10,304 x 10,304 pixel covariance matrix, use n x n.
    covariance = (Xc @ Xc.T) / (len(Xc) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)

    # Sort from largest eigenvalue to smallest.
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    # Ignore tiny numerical eigenvalues and map eigenvectors to pixel space.
    valid = eigenvalues > 1e-10
    eigenvalues = eigenvalues[valid]
    eigenvectors = eigenvectors[:, valid]
    eigenfaces = Xc.T @ eigenvectors
    eigenfaces /= np.maximum(np.linalg.norm(eigenfaces, axis=0), 1e-12)

    k = min(k, eigenfaces.shape[1])
    components = eigenfaces[:, :k]
    variance_percent = eigenvalues / eigenvalues.sum() * 100
    return mean_face, components, variance_percent


def nearest_neighbour(X_train, X_test, y_train, mean_face, components):
    """Project faces into PCA space and classify by Euclidean distance."""
    train_scores = (X_train - mean_face) @ components
    test_scores = (X_test - mean_face) @ components
    predictions = []
    for row in test_scores:
        distances = np.linalg.norm(train_scores - row, axis=1)
        predictions.append(y_train[np.argmin(distances)])
    return np.array(predictions)


def show_plots(samples, mean_face, components, variance, results, accuracy):
    """Show synthetic examples, eigenfaces, mean face and evaluation plots."""
    fig1, ax1 = plt.subplots(2, 5, figsize=(12, 6))
    fig1.suptitle("Sample Synthetic Face-Like Images", fontsize=15)
    for ax, (label, face) in zip(ax1.flat, samples):
        ax.imshow(face, cmap="gray", vmin=0, vmax=1)
        ax.set_title(label, fontsize=9)
        ax.axis("off")
    plt.tight_layout()

    fig2, ax2 = plt.subplots(2, 5, figsize=(12, 6))
    fig2.suptitle("First 10 Eigenfaces (Principal Components)", fontsize=15)
    for i, ax in enumerate(ax2.flat):
        if i < components.shape[1]:
            ax.imshow(components[:, i].reshape(HEIGHT, WIDTH), cmap="gray")
            ax.set_title(f"PC {i + 1}")
        ax.axis("off")
    plt.tight_layout()

    fig3, ax3 = plt.subplots(2, 2, figsize=(12, 8))
    fig3.suptitle("Face Recognition Using Classical PCA — Synthetic Data", fontsize=14)
    ax3[0, 0].imshow(mean_face.reshape(HEIGHT, WIDTH), cmap="gray")
    ax3[0, 0].set_title("Mean Synthetic Face")
    ax3[0, 0].axis("off")

    count = min(20, len(variance))
    ax3[0, 1].bar(np.arange(1, count + 1), variance[:count])
    ax3[0, 1].set_title("Explained Variance — First 20 PCs")
    ax3[0, 1].set_xlabel("Principal Component")
    ax3[0, 1].set_ylabel("Variance Explained (%)")
    ax3[0, 1].grid(axis="y", alpha=.3)

    correct = int(results["Correct"].sum())
    incorrect = len(results) - correct
    ax3[1, 0].bar(["Correct", "Incorrect"], [correct, incorrect])
    ax3[1, 0].set_title(f"Test Predictions — Accuracy: {accuracy:.2f}%")
    ax3[1, 0].set_ylabel("Number of test images")

    ax3[1, 1].axis("off")
    text = "Sample test predictions\n\n"
    for _, row in results.head(8).iterrows():
        status = "CORRECT" if row["Correct"] else "WRONG"
        text += f"{status}: {row['Actual person']} -> {row['Predicted person']}\n"
    ax3[1, 1].text(.02, .98, text, va="top", fontsize=9)
    plt.tight_layout()
    plt.show()


def main():
    print("Generating synthetic face dataset...")
    X, metadata, samples = generate_dataset()
    train_ids, test_ids = split_data(metadata)

    X_train, X_test = X[train_ids], X[test_ids]
    y_train = metadata.iloc[train_ids]["subject"].to_numpy()
    y_test = metadata.iloc[test_ids]["subject"].to_numpy()

    print("\nSYNTHETIC DATASET DETAILS")
    print("-------------------------")
    print(f"Total images: {len(metadata)}")
    print(f"Synthetic identities: {metadata['subject'].nunique()}")
    print(f"Image size: {HEIGHT} x {WIDTH}")
    print(f"Features per image: {X.shape[1]}")
    print(f"Training images: {len(train_ids)}")
    print(f"Testing images: {len(test_ids)}")

    mean_face, components, variance = classical_pca(X_train, N_COMPONENTS)
    predictions = nearest_neighbour(X_train, X_test, y_train, mean_face, components)
    accuracy = np.mean(predictions == y_test) * 100

    # Pandas stores and exports every test prediction.
    results = pd.DataFrame({
        "Actual person": y_test,
        "Predicted person": predictions,
        "Correct": predictions == y_test
    })
    results.to_csv("synthetic_recognition_results.csv", index=False)

    print("\nPCA AND RECOGNITION RESULTS")
    print("---------------------------")
    print(f"Principal components used: {components.shape[1]}")
    print(f"Variance retained by selected components: {variance[:components.shape[1]].sum():.2f}%")
    print(f"Correct predictions: {int(results['Correct'].sum())}")
    print(f"Incorrect predictions: {int((~results['Correct']).sum())}")
    print(f"Synthetic test accuracy: {accuracy:.2f}%")
    print("\nFirst 15 test predictions:")
    print(results.head(15).to_string(index=False))
    print("\nSaved predictions to synthetic_recognition_results.csv")

    show_plots(samples, mean_face, components, variance, results, accuracy)


if __name__ == "__main__":
    main()
