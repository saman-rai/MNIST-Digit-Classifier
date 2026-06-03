"""
CNN Model for MNIST Handwritten Digit Classification
=====================================================
Uses TensorFlow/Keras for the CNN and OpenCV for image preprocessing.
Dataset: MNIST (loaded via tensorflow.keras.datasets)
Split: 80% training, 20% testing
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical

# -------------------------------
# 1. LOAD AND PREPROCESS DATASET
# -------------------------------

print("=" * 60)
print("MNIST Handwritten Digit Classification using CNN")
print("=" * 60)

# Load MNIST dataset from Keras
(x_train_full, y_train_full), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"\nOriginal training set size: {x_train_full.shape[0]}")
print(f"Original test set size:     {x_test.shape[0]}")
print(f"Image dimensions:           {x_train_full.shape[1]}x{x_train_full.shape[2]}")
print(f"Number of classes:          {len(np.unique(y_train_full))}")

# Combine train and test, then split 80/20
x_all = np.concatenate([x_train_full, x_test], axis=0)
y_all = np.concatenate([y_train_full, y_test], axis=0)

x_train, x_val, y_train, y_val = train_test_split(
    x_all, y_all, test_size=0.20, random_state=42, stratify=y_all
)

print(f"\nAfter 80/20 split:")
print(f"Training set:   {x_train.shape[0]} samples")
print(f"Validation set: {x_val.shape[0]} samples")

# -------------------------------
# 2. PREPROCESS WITH OPENCV
# -------------------------------

def preprocess_images(images):
    """
    Preprocess images using OpenCV:
    - Reshape to add channel dimension (28,28) -> (28,28,1)
    - Normalize pixel values to [0, 1]
    - Apply Gaussian blur for slight noise reduction (optional augmentation help)
    """
    processed = []
    for img in images:
        img_uint8 = img.astype(np.uint8)
        blurred = cv2.GaussianBlur(img_uint8, (3, 3), 0)
        normalized = blurred.astype(np.float32) / 255.0
        processed.append(normalized)
    return np.array(processed).reshape(-1, 28, 28, 1)


x_train_proc = preprocess_images(x_train)
x_val_proc = preprocess_images(x_val)

# One-hot encode labels
y_train_cat = to_categorical(y_train, 10)
y_val_cat = to_categorical(y_val, 10)

print(f"\nTraining data shape:   {x_train_proc.shape}")
print(f"Validation data shape: {x_val_proc.shape}")

# -------------------------------
# 3. DATA AUGMENTATION
# -------------------------------

data_augmentation = keras.Sequential([
    layers.RandomRotation(0.08, fill_mode='constant', fill_value=0),
    layers.RandomTranslation(0.08, 0.08, fill_mode='constant', fill_value=0),
    layers.RandomZoom(0.08, fill_mode='constant', fill_value=0),
], name="data_augmentation")

# -------------------------------
# 4. BUILD CNN MODEL
# -------------------------------

"""
Architecture reasoning:
- Block 1: Two Conv2D(32, 3x3) layers -
  Stacking two 3x3 convolutions gives the same receptive field as one 5x5
  but with fewer parameters and more non-linearity. BN accelerates training.
- MaxPooling2D(2x2) halves spatial dimensions, reducing computation and
  providing translation invariance.
- Dropout(0.25) after pooling for regularization.
- Block 2: Two Conv2D(64, 3x3) layers with more filters to learn
  higher-level features (curves, loops, digit patterns).
- Dropout(0.25) before dense layers.
- Dense(128) + ReLU with BatchNorm + Dropout(0.5) -
  128 neurons is sufficient for combining learned features.
  Higher dropout (0.5) here since dense layers are prone to overfitting.
- Output: Dense(10) + Softmax for 10-class classification.
"""


def build_cnn(input_shape=(28, 28, 1), num_classes=10):
    model = models.Sequential(name="MNIST_CNN")

    # Input + Augmentation
    model.add(layers.Input(shape=input_shape))
    model.add(data_augmentation)

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding='same', name='conv1_1'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    model.add(layers.Conv2D(32, (3, 3), padding='same', name='conv1_2'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    model.add(layers.MaxPooling2D((2, 2), name='pool1'))
    model.add(layers.Dropout(0.25, name='drop1'))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding='same', name='conv2_1'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    model.add(layers.Conv2D(64, (3, 3), padding='same', name='conv2_2'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))

    model.add(layers.MaxPooling2D((2, 2), name='pool2'))
    model.add(layers.Dropout(0.25, name='drop2'))

    # Classifier
    model.add(layers.Flatten(name='flatten'))
    model.add(layers.Dense(128, name='fc1'))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation('relu'))
    model.add(layers.Dropout(0.5, name='drop3'))

    model.add(layers.Dense(num_classes, activation='softmax', name='output'))

    return model


model = build_cnn()
model.summary()

# -------------------------------
# 5. COMPILE MODEL
# -------------------------------

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# 6. CALLBACKS
# -------------------------------

early_stop = keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=8,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=4,
    min_lr=1e-6,
    verbose=1
)

# -------------------------------
# 7. TRAIN MODEL
# -------------------------------

print("\n" + "=" * 60)
print("TRAINING")
print("=" * 60)

history = model.fit(
    x_train_proc, y_train_cat,
    batch_size=128,
    epochs=50,
    validation_data=(x_val_proc, y_val_cat),
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# -------------------------------
# 8. EVALUATE MODEL
# -------------------------------

print("\n" + "=" * 60)
print("EVALUATION")
print("=" * 60)

val_loss, val_accuracy = model.evaluate(x_val_proc, y_val_cat, verbose=0)
print(f"\nValidation Loss:     {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy * 100:.2f}%)")

# Predictions
y_pred = model.predict(x_val_proc)
y_pred_classes = np.argmax(y_pred, axis=1)

# Classification report
print("\nClassification Report:")
print(classification_report(y_val, y_pred_classes, digits=4))

# -------------------------------
# 9. VISUALIZATION
# -------------------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Training history
axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy')
axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy')
axes[0, 0].set_title('Model Accuracy')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].legend()
axes[0, 0].grid(True)

axes[0, 1].plot(history.history['loss'], label='Train Loss')
axes[0, 1].plot(history.history['val_loss'], label='Val Loss')
axes[0, 1].set_title('Model Loss')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].legend()
axes[0, 1].grid(True)

# Confusion matrix
cm = confusion_matrix(y_val, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0])
axes[1, 0].set_title('Confusion Matrix')
axes[1, 0].set_xlabel('Predicted')
axes[1, 0].set_ylabel('True')

# Sample predictions
sample_indices = np.random.choice(len(x_val_proc), 15, replace=False)
axes[1, 1].set_title('Sample Predictions (True / Pred)')
axes[1, 1].axis('off')

for i, idx in enumerate(sample_indices):
    row, col = divmod(i, 5)
    # Reverse normalization for display
    img_disp = (x_val_proc[idx].reshape(28, 28) * 255).astype(np.uint8)
    true_label = y_val[idx]
    pred_label = y_pred_classes[idx]
    color = 'green' if true_label == pred_label else 'red'

    # Place small images using inset_axes or just use subplot grid
    inset = axes[1, 1].inset_axes([col * 0.2, 1 - (row + 1) * 0.33, 0.16, 0.28])
    inset.imshow(img_disp, cmap='gray')
    inset.set_title(f'{true_label}/{pred_label}', fontsize=8, color=color)
    inset.axis('off')

plt.tight_layout()
plt.savefig('evaluation_results.png', dpi=150, bbox_inches='tight')
plt.show()

print("\n" + "=" * 60)
print("Results saved to evaluation_results.png")
print("Model training complete.")
print("=" * 60)
