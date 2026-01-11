# %%
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
import warnings
warnings.filterwarnings('ignore')

# %%
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# %%
data_dir = "data"
img_size = (224, 224)
img_channels = 3
batch_size = 16  # Smaller batch size for limited data
AUTOTUNE = tf.data.AUTOTUNE

# %%
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    image_size=img_size,
    batch_size=batch_size,
    color_mode='rgb',
    shuffle=True,
    validation_split=0.2,
    subset='training',
    seed=42
)

val_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    image_size=img_size,
    batch_size=batch_size,
    color_mode='rgb',
    shuffle=True,
    validation_split=0.2,
    subset='validation',
    seed=42
)

num_classes = len(train_dataset.class_names)
print(f"Classes: {train_dataset.class_names}")
print(f"Number of classes: {num_classes}")

# %%
def configure_dataset(dataset):
    """Optimize dataset for performance."""
    return dataset.cache().prefetch(buffer_size=AUTOTUNE)

train_dataset = configure_dataset(train_dataset)
val_dataset = configure_dataset(val_dataset)

# %%
data_augmentation = keras.Sequential([
    layers.RandomRotation(0.15, fill_mode='reflect'),
    layers.RandomZoom(0.15, 0.15, fill_mode='reflect'),
    layers.RandomBrightness(0.1),
    layers.RandomContrast(0.1),
    layers.RandomTranslation(0.1, 0.1, fill_mode='reflect'),
], name='data_augmentation')

# %%
def preprocess(image, label):
    """Normalize image to [0, 1] range."""
    image = tf.cast(image, tf.float32) / 255.0
    return image, label

def augment(image, label):
    """Apply augmentation during training only."""
    image = data_augmentation(image, training=True)
    return image, label

# %%
# Apply preprocessing and augmentation
train_dataset = train_dataset.map(preprocess).map(augment)
val_dataset = val_dataset.map(preprocess)

# %%
def visualize_augmentation(dataset, title="Augmented Images"):
    """Visualize original vs augmented images."""
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    
    # Create a temporary dataset to get original images (without preprocessing or augmentation)
    temp_dataset = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        image_size=img_size,
        batch_size=5,  # Small batch for visualization
        color_mode='rgb',
        shuffle=True,
        seed=42
    )
    
    # Get original images and normalize to [0, 1] for consistency with augmentation pipeline
    for images, labels in temp_dataset.take(1):
        orig_images = images.numpy() / 255.0
        break
    
    # Apply augmentation to the normalized images
    aug_images = data_augmentation(tf.convert_to_tensor(orig_images), training=True)
    
    # Clip augmented images to [0, 1] to prevent display issues
    aug_images = tf.clip_by_value(aug_images, 0.0, 1.0)
    
    for i in range(5):
        # Original (top row)
        axes[0, i].imshow(orig_images[i])
        axes[0, i].axis('off')
        axes[0, i].set_title('Original')
        
        # Augmented (bottom row)
        axes[1, i].imshow(aug_images[i].numpy())
        axes[1, i].axis('off')
        axes[1, i].set_title('Augmented')
    
    plt.suptitle(title, fontsize=14)
    plt.tight_layout()
    plt.show()

# Visualize augmented images
visualize_augmentation(train_dataset, "Data Augmentation Examples")

# %%
# Load MobileNetV2 pretrained on ImageNet
base_model = MobileNetV2(
    input_shape=img_size + (img_channels,),
    include_top=False,
    weights='imagenet',
    pooling='avg'
)

# Freeze base model initially
base_model.trainable = False

# %%
# Build model with regularization for limited data
regularizer = regularizers.l2(0.01)

inputs = layers.Input(shape=img_size + (img_channels,), name='input_layer')
x = base_model(inputs, training=False)
x = layers.Dropout(0.5)(x)
x = layers.Dense(64, activation='relu', kernel_regularizer=regularizer)(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation='softmax', name='output_layer')(x)

model = models.Model(inputs=inputs, outputs=outputs)
model.summary()

# %%
# Use lower learning rate for limited data
optimizer = keras.optimizers.Adam(
    learning_rate=0.0001,
    beta_1=0.9,
    beta_2=0.999,
    epsilon=1e-07
)

loss = keras.losses.SparseCategoricalCrossentropy()
metrics = ['accuracy']

model.compile(
    optimizer=optimizer,
    loss=loss,
    metrics=metrics
)

# %%
# Callbacks for better training
checkpoint_cb = callbacks.ModelCheckpoint(
    'best_model.keras',
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

early_stop_cb = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=20,
    restore_best_weights=True,
    verbose=1
)

reduce_lr_cb = callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-7,
    verbose=1
)

# %%
# Phase 1: Train only the top layers
print("Phase 1: Training top layers only...")
history_phase1 = model.fit(
    train_dataset,
    epochs=50,
    validation_data=val_dataset,
    callbacks=[checkpoint_cb, early_stop_cb, reduce_lr_cb]
)

# %%
# Phase 2: Fine-tune last few layers of base model
print("\nPhase 2: Fine-tuning base model...")
base_model.trainable = True

# Unfreeze only last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Count trainable parameters
trainable_count = sum([layer.trainable for layer in model.layers])
print(f"Trainable layers: {trainable_count}")

# Recompile with lower learning rate for fine-tuning
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.00001),
    loss=loss,
    metrics=metrics
)

# %%
# Fine-tune with fewer epochs
history_phase2 = model.fit(
    train_dataset,
    epochs=15,
    validation_data=val_dataset,
    callbacks=[checkpoint_cb, early_stop_cb, reduce_lr_cb]
)

# %%
def plot_training_history(histories, titles):
    """Plot training and validation metrics."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    colors = ['blue', 'green']
    
    for idx, (history, title) in enumerate(zip(histories, titles)):
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], 
                        label=f'{title} Train', color=colors[idx], linestyle='-')
        axes[0, 0].plot(history.history['val_accuracy'], 
                        label=f'{title} Val', color=colors[idx], linestyle='--')
        
        # Loss
        axes[0, 1].plot(history.history['loss'], 
                        label=f'{title} Train', color=colors[idx], linestyle='-')
        axes[0, 1].plot(history.history['val_loss'], 
                        label=f'{title} Val', color=colors[idx], linestyle='--')
    
    axes[0, 0].set_title('Model Accuracy')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].set_title('Model Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0,1].legend()
    axes[0, 1].grid(True)
    
    # Combined accuracy
    axes[1, 0].plot(history_phase1.history['accuracy'], 
                    label='Phase 1 Train', color='blue')
    axes[1, 0].plot(history_phase1.history['val_accuracy'], 
                    label='Phase 1 Val', color='blue', linestyle='--')
    axes[1, 0].plot(history_phase2.history['accuracy'], 
                    label='Phase 2 Train', color='green')
    axes[1, 0].plot(history_phase2.history['val_accuracy'], 
                    label='Phase 2 Val', color='green', linestyle='--')
    axes[1, 0].axvline(x=len(history_phase1.history['accuracy'])-1, 
                       color='red', linestyle=':', label='Phase Transition')
    axes[1, 0].set_title('Combined Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()

plot_training_history(
    [history_phase1, history_phase2],
    ['Phase 1 (Frozen)', 'Phase 2 (Fine-tune)']
)

# %%
# Evaluate model
print("\n" + "="*50)
print("Final Model Evaluation")
print("="*50)

train_loss, train_acc = model.evaluate(train_dataset, verbose=1)
val_loss, val_acc = model.evaluate(val_dataset, verbose=1)

print(f"\nTraining Accuracy: {train_acc:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

# %%
train_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    data_dir,
    image_size=img_size,
    batch_size=batch_size,
    color_mode='rgb',
    shuffle=True,
    validation_split=0.2,
    subset='training',
    seed=42
)

# %%
# Generate predictions and confusion matrix
from sklearn.metrics import classification_report, confusion_matrix

y_true = []
y_pred = []

for images, labels in val_dataset:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)
labels = train_dataset.class_names
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=labels))

# Plot confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels,
            yticklabels=labels)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.show()

# %%
# Save final model
model.save('mymodel.keras')
print("Model saved as 'mymodel.keras'")

# %%
# Example: Make predictions on new images
def predict_image(image_path, model, class_names):
    """Predict class for a single image."""
    img = keras.preprocessing.image.load_img(
        image_path, target_size=img_size
    )
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Create batch
    img_array = img_array / 255.0  # Normalize
    
    predictions = model.predict(img_array, verbose=0)
    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = np.max(predictions[0])
    
    return predicted_class, confidence

# Usage example:
# predicted_class, confidence = predict_image('path/to/image.jpg', model, train_dataset.class_names)
# print(f"Predicted: {predicted_class} (confidence: {confidence:.2f})")

# %%
# predict_image("data/man3/c.jpg", model, labels)

# # %%
# # print(predict_image("data/dipak/b.jpeg", model, labels))
# print(predict_image("data/ram/c.jpeg", model, labels))
# print(predict_image("data/shyam/a.jpeg", model, labels))
# # print(predict_image("data/dipak/c.jpeg", model, labels))
# print(predict_image("data/ram/a.jpeg", model, labels))

# %%
def run_camera_classification(model, class_names, smoothing=5, display_size=(640, 480)):
    """
    Real-time camera classification with multiple class display.
    
    Args:
        model: Trained Keras model
        class_names: List of class names
        smoothing: Number of frames to average predictions (reduces flickering)
        display_size: Window size (width, height)
    
    Controls:
        'q' - Quit application
        's' - Save snapshot with prediction overlay
    """
    import cv2
    import time
    from datetime import datetime
    
    # Colors for visualization
    COLORS = {
        'primary': (0, 255, 0),    # Green
        'secondary': (255, 255, 0), # Cyan
        'tertiary': (0, 165, 255),  # Orange
        'background': (0, 0, 0),
        'white': (255, 255, 255)
    }
    
    # Prediction smoothing buffer
    pred_buffer = []
    
    # FPS tracking
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera. Make sure webcam is connected.")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, display_size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, display_size[1])
    
    print("=" * 60)
    print("Camera Classification Started")
    print("=" * 60)
    print(f"Model: {len(class_names)} classes: {class_names}")
    print(f"Prediction smoothing: {smoothing} frames")
    print("Controls: 'q' = Quit | 's' = Save snapshot")
    print("=" * 60)
    
    window_name = 'Real-Time Classification'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, *display_size)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame")
            break
        
        # Create a copy for display
        display_frame = frame.copy()
        
        # Preprocess frame for model
        img = cv2.resize(frame, img_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Get predictions
        preds = model.predict(img, verbose=0)[0]
        
        # Smooth predictions using rolling average
        pred_buffer.append(preds.copy())
        if len(pred_buffer) > smoothing:
            pred_buffer.pop(0)
        avg_preds = np.mean(pred_buffer, axis=0)
        
        # Get top 3 predictions
        top_indices = np.argsort(avg_preds)[::-1][:3]
        
        # Calculate FPS
        fps_frame_count += 1
        if time.time() - fps_start_time >= 1.0:
            current_fps = fps_frame_count / (time.time() - fps_start_time)
            fps_frame_count = 0
            fps_start_time = time.time()
        
        # Draw prediction panel on the right side
        panel_width = 220
        panel_height = display_size[1]
        panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        panel[:] = (30, 30, 30)
        
        # Draw header
        cv2.putText(panel, 'PREDICTIONS', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS['white'], 2)
        cv2.line(panel, (10, 40), (panel_width - 10, 40), COLORS['primary'], 2)
        
        # Draw top 3 predictions with confidence bars
        colors = [COLORS['primary'], COLORS['secondary'], COLORS['tertiary']]
        bar_max_width = 180
        
        for rank, idx in enumerate(top_indices):
            y_offset = 70 + rank * 70
            
            # Get prediction info
            class_name = class_names[idx]
            confidence = avg_preds[idx]
            
            # Draw rank indicator
            cv2.circle(panel, (25, y_offset + 10), 12, colors[rank], -1)
            cv2.putText(panel, str(rank + 1), (21, y_offset + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['white'], 2)
            
            # Draw class name and confidence
            conf_text = f"{confidence * 100:.1f}%"
            cv2.putText(panel, class_name, (50, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[rank], 2)
            cv2.putText(panel, conf_text, (panel_width - 60, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[rank], 2)
            
            # Draw confidence bar background
            bar_bg_x = 50
            bar_bg_y = y_offset + 15
            bar_bg_w = bar_max_width
            bar_bg_h = 12
            cv2.rectangle(panel, (bar_bg_x, bar_bg_y), 
                         (bar_bg_x + bar_bg_w, bar_bg_y + bar_bg_h),
                         (100, 100, 100), -1)
            
            # Draw confidence bar
            bar_w = int(bar_max_width * confidence)
            cv2.rectangle(panel, (bar_bg_x, bar_bg_y), 
                         (bar_bg_x + bar_w, bar_bg_y + bar_bg_h),
                         colors[rank], -1)
        
        # Draw FPS at bottom
        cv2.putText(panel, f'FPS: {current_fps:.1f}', (10, panel_height - 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['white'], 1)
        
        # Draw controls help
        cv2.putText(panel, "'q' Quit | 's' Save", (10, panel_height - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
        
        # Combine frame and panel
        combined = np.hstack([display_frame, panel])
        
        # Draw main prediction label on video
        main_pred = class_names[top_indices[0]]
        main_conf = avg_preds[top_indices[0]] * 100
        label = f"{main_pred}: {main_conf:.1f}%"
        
        # Draw label background
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
        cv2.rectangle(combined, (10, 10), (15 + label_size[0], 50), (0, 0, 0), -1)
        cv2.putText(combined, label, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLORS['primary'], 2)
        
        # Display combined frame
        cv2.imshow(window_name, combined)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nExiting camera classification...")
            break
        
        elif key == ord('s'):
            # Save snapshot with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"snapshot_{main_pred}_{timestamp}.jpg"
            cv2.imwrite(filename, combined)
            print(f"Snapshot saved: {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed.")

# Usage example:
# run_camera_classification(model, labels, smoothing=5)

# %%
# Quick test: Classify a single image from file
def test_classification(image_path, model, class_names, display=True):
    """
    Test classification on a single image file.
    
    Args:
        image_path: Path to image file
        model: Trained Keras model
        class_names: List of class names
        display: Whether to display the image with prediction
    """
    import matplotlib.pyplot as plt
    
    # Load and preprocess image
    img = keras.preprocessing.image.load_img(image_path, target_size=img_size)
    img_array = keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Predict
    preds = model.predict(img_array, verbose=0)[0]
    
    # Get top 3 predictions
    top_indices = np.argsort(preds)[::-1][:3]
    
    print(f"\nImage: {image_path}")
    print("-" * 40)
    print("Top Predictions:")
    for rank, idx in enumerate(top_indices):
        print(f"  {rank + 1}. {class_names[idx]}: {preds[idx] * 100:.2f}%")
    
    print(f"\nPredicted: {class_names[top_indices[0]]} ({preds[top_indices[0]] * 100:.2f}%)")
    
    if display:
        plt.figure(figsize=(10, 4))
        
        # Show image
        plt.subplot(1, 2, 1)
        img_display = keras.preprocessing.image.load_img(image_path)
        plt.imshow(img_display)
        plt.title(f"Predicted: {class_names[top_indices[0]]}\n({preds[top_indices[0]] * 100:.1f}%)")
        plt.axis('off')
        
        # Show confidence bar chart
        plt.subplot(1, 2, 2)
        colors = ['green', 'cyan', 'orange']
        bars = plt.bar(range(3), [preds[i] * 100 for i in top_indices], color=colors)
        plt.xticks(range(3), [class_names[i] for i in top_indices])
        plt.ylabel('Confidence (%)')
        plt.title('Top 3 Predictions')
        plt.ylim(0, 100)
        
        for bar, conf in zip(bars, [preds[i] * 100 for i in top_indices]):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, 
                    f'{conf:.1f}%', ha='center', fontsize=10)
        
        plt.tight_layout()
        plt.show()
    
    return class_names[top_indices[0]], preds[top_indices[0]]

# Example usage:
# test_classification("path/to/test/image.jpg", model, train_dataset.class_names)

# %%
# Batch classification on all validation images
def evaluate_on_validation(model, val_dataset, class_names):
    """
    Evaluate model on validation set and show results per class.
    """
    from sklearn.metrics import classification_report, confusion_matrix
    
    y_true = []
    y_pred = []
    y_probs = []
    
    print("Evaluating on validation set...")
    
    for images, labels in val_dataset:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
        y_probs.extend(preds)
    
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_probs = np.array(y_probs)
    
    print("\n" + "=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Per-class accuracy
    print("\nPer-Class Accuracy:")
    for i, name in enumerate(class_names):
        mask = y_true == i
        if mask.sum() > 0:
            acc = (y_pred[mask] == i).sum() / mask.sum() * 100
            print(f"  {name}: {acc:.1f}% ({mask.sum()} samples)")
    
    # Overall accuracy
    overall_acc = (y_pred == y_true).sum() / len(y_true) * 100
    print(f"\nOverall Accuracy: {overall_acc:.1f}%")
    
    # Confidence analysis
    correct_conf = y_probs[np.arange(len(y_true)), y_true].mean() * 100
    incorrect_conf = y_probs[~(np.arange(len(y_true)) == y_true)].mean() * 100
    print(f"\nAverage Confidence:")
    print(f"  Correct predictions: {correct_conf:.1f}%")
    print(f"  Incorrect predictions: {incorrect_conf:.1f}%")
    
    # Plot confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.show()
    
    return overall_acc

# Usage:
# evaluate_on_validation(model, val_dataset, train_dataset.class_names)

# %%
# Quick Commands Summary
print("=" * 60)
print("QUICK REFERENCE - Available Functions")
print("=" * 60)
print("\n1. Train Model:")
print("   (Already trained - see cells above)")

print("\n2. Test on Single Image:")
print("   test_classification('path/to/image.jpg', model, train_dataset.class_names)")

print("\n3. Evaluate on Validation Set:")
print("   evaluate_on_validation(model, val_dataset, train_dataset.class_names)")

print("\n4. Run Real-Time Camera Classification:")
print("   run_camera_classification(model, train_dataset.class_names, smoothing=5)")
print("   Controls: 'q' = quit, 's' = save snapshot")

print("\n5. Predict Single Image (returns only prediction):")
print("   predict_image('path/to/image.jpg', model, train_dataset.class_names)")

print("\n" + "=" * 60)
print("Current Model Stats:")
print(f"  Classes: {train_dataset.class_names}")
print(f"  Validation Accuracy: {val_acc:.1%}")
print("=" * 60)

# %%



