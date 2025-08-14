import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
import sys
import os
import matplotlib.pyplot as plt
from PIL import Image
import argparse
from pathlib import Path

# Suppress TensorFlow warnings for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ===== 1. Load the saved model =====
MODEL_PATH = "fruit_quality_model.h5"

def load_model():
    """Load the trained model"""
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file '{MODEL_PATH}' not found.")
        print("   Make sure you have trained the model first using train_fruit_quality.py")
        return None
    
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully.")
        return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

# ===== 2. Define your class labels =====
# Make sure the order matches your training ImageDataGenerator's class_indices
class_names = ["Fresh", "Mild", "Rotten"]

# Color mapping for better visualization
class_colors = {
    "Fresh": "green",
    "Mild": "orange", 
    "Rotten": "red"
}

# ===== 3. Image preprocessing function =====
def preprocess_image(img_path, target_size=(224, 224)):
    """Load and preprocess image for prediction"""
    try:
        img = image.load_img(img_path, target_size=target_size)
        img_array = image.img_to_array(img)
        img_array = img_array / 255.0  # Normalize to [0,1]
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        return img_array, img
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        return None, None

# ===== 4. Function to predict a single image =====
def predict_image(model, img_path, show_image=True, save_result=False):
    """Predict fruit quality for a single image"""
    if not os.path.exists(img_path):
        print(f"❌ Image file '{img_path}' not found.")
        return None
    
    print(f"\n🖼  Analyzing image: {os.path.basename(img_path)}")
    print("─" * 50)
    
    # Preprocess image
    img_array, original_img = preprocess_image(img_path)
    if img_array is None:
        return None
    
    # Make prediction
    try:
        predictions = model.predict(img_array, verbose=0)
        predicted_index = np.argmax(predictions)
        predicted_label = class_names[predicted_index]
        confidence = predictions[0][predicted_index] * 100
        
        # Get all class probabilities
        probabilities = predictions[0] * 100
        
        # Display results
        print(f"🔍 Prediction: {predicted_label}")
        print(f"📊 Confidence: {confidence:.2f}%")
        print(f"\n📈 All probabilities:")
        for i, (class_name, prob) in enumerate(zip(class_names, probabilities)):
            marker = "★" if i == predicted_index else "  "
            print(f"   {marker} {class_name}: {prob:.2f}%")
        
        # Show image with prediction
        if show_image:
            display_result(original_img, predicted_label, confidence, probabilities, img_path)
        
        # Save result if requested
        if save_result:
            save_prediction_result(original_img, predicted_label, confidence, probabilities, img_path)
        
        return {
            'predicted_label': predicted_label,
            'confidence': confidence,
            'probabilities': probabilities,
            'image_path': img_path
        }
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return None

# ===== 5. Display results with visualization =====
def display_result(img, predicted_label, confidence, probabilities, img_path):
    """Display image with prediction results"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Show original image
    ax1.imshow(img)
    ax1.set_title(f"Input Image\n{os.path.basename(img_path)}", fontsize=12)
    ax1.axis('off')
    
    # Show prediction probabilities as bar chart
    colors = [class_colors[class_name] for class_name in class_names]
    bars = ax2.bar(class_names, probabilities, color=colors, alpha=0.7)
    ax2.set_title(f"Prediction: {predicted_label}\nConfidence: {confidence:.1f}%", fontsize=12)
    ax2.set_ylabel('Probability (%)')
    ax2.set_ylim(0, 100)
    
    # Highlight the predicted class
    predicted_idx = class_names.index(predicted_label)
    bars[predicted_idx].set_alpha(1.0)
    bars[predicted_idx].set_edgecolor('black')
    bars[predicted_idx].set_linewidth(2)
    
    # Add percentage labels on bars
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{prob:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

# ===== 6. Save prediction result =====
def save_prediction_result(img, predicted_label, confidence, probabilities, img_path):
    """Save prediction visualization to file"""
    output_dir = "prediction_results"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create filename
    base_name = Path(img_path).stem
    output_path = os.path.join(output_dir, f"{base_name}_prediction.png")
    
    # Create and save the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Show original image
    ax1.imshow(img)
    ax1.set_title(f"Input Image\n{os.path.basename(img_path)}", fontsize=12)
    ax1.axis('off')
    
    # Show prediction probabilities
    colors = [class_colors[class_name] for class_name in class_names]
    bars = ax2.bar(class_names, probabilities, color=colors, alpha=0.7)
    ax2.set_title(f"Prediction: {predicted_label}\nConfidence: {confidence:.1f}%", fontsize=12)
    ax2.set_ylabel('Probability (%)')
    ax2.set_ylim(0, 100)
    
    # Highlight predicted class
    predicted_idx = class_names.index(predicted_label)
    bars[predicted_idx].set_alpha(1.0)
    bars[predicted_idx].set_edgecolor('black')
    bars[predicted_idx].set_linewidth(2)
    
    # Add percentage labels
    for bar, prob in zip(bars, probabilities):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{prob:.1f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"💾 Result saved to: {output_path}")

# ===== 7. Batch prediction function =====
def predict_batch(model, image_folder, show_images=False, save_results=True):
    """Predict quality for all images in a folder"""
    if not os.path.exists(image_folder):
        print(f"❌ Folder '{image_folder}' not found.")
        return
    
    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # Find all image files
    image_files = []
    for file in os.listdir(image_folder):
        if any(file.lower().endswith(ext) for ext in image_extensions):
            image_files.append(os.path.join(image_folder, file))
    
    if not image_files:
        print(f"❌ No image files found in '{image_folder}'")
        return
    
    print(f"🔍 Found {len(image_files)} images to analyze...")
    print("=" * 60)
    
    results = []
    for i, img_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {os.path.basename(img_path)}")
        result = predict_image(model, img_path, show_image=show_images, save_result=save_results)
        if result:
            results.append(result)
    
    # Summary statistics
    if results:
        print("\n" + "=" * 60)
        print("📊 BATCH PREDICTION SUMMARY")
        print("=" * 60)
        
        label_counts = {}
        total_confidence = 0
        
        for result in results:
            label = result['predicted_label']
            confidence = result['confidence']
            
            if label not in label_counts:
                label_counts[label] = []
            label_counts[label].append(confidence)
            total_confidence += confidence
        
        print(f"Total images processed: {len(results)}")
        print(f"Average confidence: {total_confidence/len(results):.1f}%")
        print("\nPrediction distribution:")
        
        for label in class_names:
            if label in label_counts:
                count = len(label_counts[label])
                avg_conf = np.mean(label_counts[label])
                print(f"  {label}: {count} images (avg confidence: {avg_conf:.1f}%)")
            else:
                print(f"  {label}: 0 images")

# ===== 8. Interactive mode =====
def interactive_mode(model):
    """Interactive prediction mode"""
    print("\n🎯 Interactive Fruit Quality Prediction Mode")
    print("Enter image paths (or 'quit' to exit)")
    print("Commands:")
    print("  - <image_path>: Predict single image")
    print("  - batch <folder_path>: Predict all images in folder")
    print("  - quit: Exit")
    print("─" * 50)
    
    while True:
        try:
            user_input = input("\n📝 Enter command: ").strip()
            
            if user_input.lower() == 'quit':
                print("👋 Goodbye!")
                break
            elif user_input.startswith('batch '):
                folder_path = user_input[6:].strip()
                predict_batch(model, folder_path, show_images=False, save_results=True)
            elif user_input:
                predict_image(model, user_input, show_image=True, save_result=False)
            else:
                print("Please enter a valid command.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

# ===== 9. Main function =====
def main():
    """Main function to handle command line arguments"""
    parser = argparse.ArgumentParser(
        description="Fruit Quality Prediction Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python predict.py image.jpg                    # Predict single image
  python predict.py --batch images/              # Predict all images in folder
  python predict.py --interactive                # Interactive mode
  python predict.py image.jpg --save             # Predict and save result
        """
    )
    
    parser.add_argument('image_path', nargs='?', help='Path to image file')
    parser.add_argument('--batch', metavar='FOLDER', help='Process all images in folder')
    parser.add_argument('--interactive', action='store_true', help='Enter interactive mode')
    parser.add_argument('--save', action='store_true', help='Save prediction results')
    parser.add_argument('--no-display', action='store_true', help='Don\'t display images')
    
    args = parser.parse_args()
    
    # Load model
    model = load_model()
    if model is None:
        sys.exit(1)
    
    # Determine mode
    if args.interactive:
        interactive_mode(model)
    elif args.batch:
        predict_batch(model, args.batch, 
                     show_images=not args.no_display, 
                     save_results=args.save)
    elif args.image_path:
        predict_image(model, args.image_path, 
                     show_image=not args.no_display, 
                     save_result=args.save)
    else:
        # If no arguments provided, show usage
        parser.print_help()
        print("\n💡 Tip: Use --interactive for interactive mode")

# ===== 10. Entry point =====
if __name__ == "__main__":
    main()