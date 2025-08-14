import os
import shutil
import random
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt
from collections import defaultdict

# Set random seeds for reproducibility
random.seed(42)
tf.random.set_seed(42)

# ------------------------
# STEP 1 — Dataset Analysis & Preparation
# ------------------------

# Path to your current dataset folder
source_dir = os.path.join("dataset", "FruQ-multi")

dataset_dir = "dataset"
train_dir = os.path.join(dataset_dir, "train")
test_dir = os.path.join(dataset_dir, "test")

classes = ["Fresh", "Mild", "Rotten"]

# Create train/test folders if not already there
for split_dir in [train_dir, test_dir]:
    for cls in classes:
        os.makedirs(os.path.join(split_dir, cls), exist_ok=True)

# Function to determine quality from filename or folder name
def determine_quality(path_str):
    """Determine quality label from path string"""
    path_lower = path_str.lower()
    
    # Check for quality indicators in the path
    if any(keyword in path_lower for keyword in ['fresh', 'good', 'ripe']):
        return "Fresh"
    elif any(keyword in path_lower for keyword in ['mild', 'medium', 'moderate']):
        return "Mild"
    elif any(keyword in path_lower for keyword in ['rotten', 'bad', 'spoiled', 'decay']):
        return "Rotten"
    
    return None

# Function to recursively find all image files and their labels
def collect_images_with_labels(source_dir):
    """Recursively collect all images with their quality labels"""
    image_data = []
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    print(f"Scanning directory: {source_dir}")
    
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in image_extensions):
                full_path = os.path.join(root, file)
                
                # Try to determine quality from various sources
                quality = None
                
                # 1. Check filename
                quality = determine_quality(file)
                
                # 2. If not found, check parent folder names
                if quality is None:
                    path_parts = root.split(os.sep)
                    for part in reversed(path_parts):  # Check from most specific to general
                        quality = determine_quality(part)
                        if quality:
                            break
                
                if quality:
                    relative_path = os.path.relpath(full_path, source_dir)
                    image_data.append((full_path, quality, relative_path))
                    
    return image_data

# Collect all images with labels
print("Collecting images and determining labels...")
image_data = collect_images_with_labels(source_dir)

# Display statistics
quality_counts = defaultdict(int)
for _, quality, _ in image_data:
    quality_counts[quality] += 1

print(f"\nDataset Statistics:")
print(f"Total images found: {len(image_data)}")
for quality in classes:
    count = quality_counts[quality]
    print(f"{quality}: {count} images ({count/len(image_data)*100:.1f}%)")

if len(image_data) == 0:
    print("❌ No images found! Please check your dataset structure.")
    exit(1)

# Split data into train/test (80/20 split)
print("\nSplitting data into train/test sets...")
random.shuffle(image_data)

train_count = 0
test_count = 0

for img_path, quality, relative_path in image_data:
    # Create unique filename to avoid collisions
    base_name = os.path.basename(relative_path)
    folder_name = os.path.dirname(relative_path).replace(os.sep, '_')
    unique_name = f"{folder_name}_{base_name}" if folder_name else base_name
    
    if random.random() < 0.8:  # 80% for training
        dest = os.path.join(train_dir, quality, unique_name)
        train_count += 1
    else:  # 20% for testing
        dest = os.path.join(test_dir, quality, unique_name)
        test_count += 1
    
    # Copy file to destination
    try:
        shutil.copy2(img_path, dest)
    except Exception as e:
        print(f"Warning: Could not copy {img_path} to {dest}: {e}")

print(f"✅ Dataset prepared:")
print(f"   Training images: {train_count}")
print(f"   Testing images: {test_count}")

# Verify the split
print(f"\nFinal distribution:")
for split_name, split_dir in [("Train", train_dir), ("Test", test_dir)]:
    print(f"{split_name}:")
    for quality in classes:
        quality_dir = os.path.join(split_dir, quality)
        if os.path.exists(quality_dir):
            count = len([f for f in os.listdir(quality_dir) if os.path.isfile(os.path.join(quality_dir, f))])
            print(f"  {quality}: {count} images")

# ------------------------
# STEP 2 — Training Setup
# ------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
NUM_CLASSES = len(classes)

# Data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

# Only rescaling for test data
test_datagen = ImageDataGenerator(rescale=1./255)

try:
    train_data = train_datagen.flow_from_directory(
        train_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True
    )

    test_data = test_datagen.flow_from_directory(
        test_dir,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )
    
    print(f"\n✅ Data generators created successfully!")
    print(f"Training batches: {len(train_data)}")
    print(f"Testing batches: {len(test_data)}")
    print(f"Classes: {train_data.class_indices}")
    
except Exception as e:
    print(f"❌ Error creating data generators: {e}")
    exit(1)

# ------------------------
# STEP 3 — Build Model
# ------------------------
print("\nBuilding model...")

base_model = MobileNetV2(
    weights="imagenet", 
    include_top=False, 
    input_shape=(224, 224, 3)
)
base_model.trainable = False  # Freeze base model initially

# Add custom classification head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.3)(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.3)(x)
predictions = Dense(NUM_CLASSES, activation="softmax")(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("✅ Model built successfully!")
print(f"Total parameters: {model.count_params():,}")

# ------------------------
# STEP 4 — Training
# ------------------------
print(f"\nStarting training for {EPOCHS} epochs...")

# Callbacks for better training
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=5,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )
]

try:
    history = model.fit(
        train_data,
        validation_data=test_data,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    print("✅ Training completed!")
    
except Exception as e:
    print(f"❌ Training failed: {e}")
    exit(1)

# ------------------------
# STEP 5 — Evaluation & Save
# ------------------------
print("\nEvaluating model...")
try:
    loss, accuracy = model.evaluate(test_data, verbose=0)
    print(f"✅ Test Results:")
    print(f"   Loss: {loss:.4f}")
    print(f"   Accuracy: {accuracy*100:.2f}%")
    
    # Save model
    model_path = "fruit_quality_model.h5"
    model.save(model_path)
    print(f"✅ Model saved as {model_path}")
    
except Exception as e:
    print(f"❌ Evaluation failed: {e}")

# ------------------------
# STEP 6 — Plot Training History
# ------------------------
if 'history' in locals():
    plt.figure(figsize=(12, 4))
    
    # Plot accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Training Accuracy", color='blue')
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy", color='red')
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    
    # Plot loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Training Loss", color='blue')
    plt.plot(history.history["val_loss"], label="Validation Loss", color='red')
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig("training_history.png", dpi=150, bbox_inches='tight')
    plt.show()
    
    print("✅ Training plots saved as 'training_history.png'")

print("\n🎉 Script completed successfully!")
