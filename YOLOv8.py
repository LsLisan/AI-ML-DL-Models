# 📦 Install Required Packages
import subprocess
import sys
import os
import shutil
import random
import traceback
from pathlib import Path

def install_packages():
    packages = ['ultralytics', 'scikit-learn', 'pandas', 'matplotlib']
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package, "--quiet"])
            print(f"✅ Successfully installed {package}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")

install_packages()

# 📚 Import Libraries
from sklearn.model_selection import train_test_split
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt

# 🧪 Set Random Seed
random.seed(42)

# ========== CONFIGURATION ==========
SOURCE_DATA_PATH = r"D:\Yellow\dataset"
DESTINATION_PATH = r"D:\Yellow\new dataset"  # Simple path name
IMAGE_SIZE = 224
BATCH_SIZE = 1
EPOCHS = 10
WORKERS = 0  # Set to 0 to avoid multiprocessing issues

# ========== 🗂️ Create Proper YOLO Dataset Structure ==========
def create_yolo_dataset():
    """Create dataset structure exactly as YOLO expects"""
    try:
        # Remove existing dataset if it exists
        if os.path.exists(DESTINATION_PATH):
            print(f"🗑️ Removing existing dataset at {DESTINATION_PATH}")
            shutil.rmtree(DESTINATION_PATH)
        
        # Create main dataset directory
        os.makedirs(DESTINATION_PATH, exist_ok=True)
        train_dir = os.path.join(DESTINATION_PATH, 'train')
        val_dir = os.path.join(DESTINATION_PATH, 'val')
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)

        # Get and clean class names
        original_classes = [d for d in os.listdir(SOURCE_DATA_PATH) 
                           if os.path.isdir(os.path.join(SOURCE_DATA_PATH, d))]
        
        # Clean class names (YOLO is sensitive to special characters)
        class_mapping = {}
        cleaned_classes = []
        
        for cls in original_classes:
            # Remove ALL problematic characters
            cleaned = (cls.replace('*', '')
                         .replace(' ', '_')
                         .replace('__', '_')
                         .replace('___', '_')
                         .strip('_')
                         .replace('AUG_', '')  # Simplify names
                         .replace('AUG', ''))
            
            if cleaned.startswith('_'):
                cleaned = cleaned[1:]
            if cleaned.endswith('_'):
                cleaned = cleaned[:-1]
            if not cleaned:
                cleaned = f'class_{len(cleaned_classes)}'
                
            class_mapping[cls] = cleaned
            cleaned_classes.append(cleaned)
        
        print(f"📂 Processing {len(original_classes)} classes:")
        for original, cleaned in class_mapping.items():
            print(f"  {original} → {cleaned}")

        total_train, total_val = 0, 0

        # Process each class
        for original_cls, cleaned_cls in class_mapping.items():
            source_class_path = os.path.join(SOURCE_DATA_PATH, original_cls)
            
            # Get all image files
            image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif')
            images = [f for f in os.listdir(source_class_path) 
                     if f.lower().endswith(image_extensions)]

            if not images:
                print(f"⚠️ No images found in {original_cls}")
                continue

            print(f"📁 Processing {original_cls}: {len(images)} images")

            # Create class subdirectories
            train_class_dir = os.path.join(train_dir, cleaned_cls)
            val_class_dir = os.path.join(val_dir, cleaned_cls)
            os.makedirs(train_class_dir, exist_ok=True)
            os.makedirs(val_class_dir, exist_ok=True)

            # Split images
            if len(images) >= 2:
                train_imgs, val_imgs = train_test_split(images, test_size=0.2, random_state=42)
            else:
                train_imgs, val_imgs = images, []

            # Copy training images
            for img in train_imgs:
                try:
                    src = os.path.join(source_class_path, img)
                    dst = os.path.join(train_class_dir, img)
                    shutil.copy2(src, dst)
                    total_train += 1
                except Exception as e:
                    print(f"⚠️ Failed to copy train image {img}: {e}")

            # Copy validation images
            for img in val_imgs:
                try:
                    src = os.path.join(source_class_path, img)
                    dst = os.path.join(val_class_dir, img)
                    shutil.copy2(src, dst)
                    total_val += 1
                except Exception as e:
                    print(f"⚠️ Failed to copy val image {img}: {e}")

            print(f"✅ {cleaned_cls}: {len(train_imgs)} train, {len(val_imgs)} val")

        # Verify dataset structure
        print("\n🔍 Verifying dataset structure...")
        train_classes = os.listdir(train_dir)
        val_classes = os.listdir(val_dir)
        
        print(f"📁 Train classes: {sorted(train_classes)}")
        print(f"📁 Val classes: {sorted(val_classes)}")
        
        if set(train_classes) != set(val_classes):
            print("⚠️ Warning: Train and validation classes don't match!")
        
        return cleaned_classes, total_train, total_val

    except Exception as e:
        print(f"❌ Dataset creation failed: {str(e)}")
        traceback.print_exc()
        raise

# ========== 🚀 Train YOLO Model ==========
def train_yolo_model():
    """Train YOLO using the dataset directory directly"""
    try:
        print("\n🚀 Initializing YOLOv8 Classification Model...")
        
        # Load pretrained model
        model = YOLO("yolov8n-cls.pt")
        print("✅ Model loaded successfully")

        # Set up training parameters
        print(f"🎯 Training Configuration:")
        print(f"  • Dataset: {DESTINATION_PATH}")
        print(f"  • Image Size: {IMAGE_SIZE}")
        print(f"  • Epochs: {EPOCHS}")
        print(f"  • Batch Size: {BATCH_SIZE}")
        print(f"  • Workers: {WORKERS}")
        print(f"  • Device: CPU")

        # Create output directory for results
        results_dir = os.path.join(DESTINATION_PATH, 'results')
        os.makedirs(results_dir, exist_ok=True)

        print("\n🔥 Starting Training...")
        print("="*50)

        # Train the model - YOLO will automatically find train/ and val/ subdirs
        results = model.train(
            data=DESTINATION_PATH,  # Point to dataset root directory
            imgsz=IMAGE_SIZE,
            epochs=EPOCHS,
            batch=BATCH_SIZE,
            workers=WORKERS,
            device='cpu',
            optimizer='SGD',  # Changed to SGD for better stability
            lr0=0.01,           # Adjusted learning rate
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3,
            patience=50,        # Increased patience
            save=True,
            save_period=5,
            project=results_dir,
            name='rice_classification',
            exist_ok=True,
            verbose=True,
            seed=42,
            deterministic=True,
        )

        print("\n✅ Training completed successfully!")
        return results, results_dir

    except Exception as e:
        print(f"❌ Training failed: {str(e)}")
        traceback.print_exc()
        return None, None

# ========== 📈 Analyze and Visualize Results ==========
def analyze_results(results_dir):
    """Analyze training results and create visualizations"""
    try:
        # Find the results CSV file
        results_path = os.path.join(results_dir, 'rice_classification')
        csv_files = []
        
        # Search for results.csv
        for root, dirs, files in os.walk(results_path):
            for file in files:
                if file == 'results.csv':
                    csv_files.append(os.path.join(root, file))
        
        if not csv_files:
            print("❌ No results.csv found")
            print("📁 Available files in results directory:")
            for root, dirs, files in os.walk(results_dir):
                level = root.replace(results_dir, '').count(os.sep)
                indent = ' ' * 2 * level
                print(f"{indent}{os.path.basename(root)}/")
                subindent = ' ' * 2 * (level + 1)
                for file in files:
                    print(f"{subindent}{file}")
            return

        # Use the first (and hopefully only) results file
        csv_file = csv_files[0]
        print(f"📊 Analyzing results from: {csv_file}")
        
        # Load and display results
        df = pd.read_csv(csv_file)
        print(f"🎯 Training completed: {len(df)} epochs")
        
        # Display final metrics
        if len(df) > 0:
            final_metrics = df.iloc[-1]
            print("\n📈 Final Training Metrics:")
            
            # Display key metrics
            key_metrics = ['train/loss', 'val/loss', 'metrics/accuracy_top1', 'metrics/accuracy_top5']
            for metric in key_metrics:
                if metric in df.columns:
                    print(f"  • {metric}: {final_metrics[metric]:.4f}")
            
            # Find best accuracy
            if 'metrics/accuracy_top1' in df.columns:
                best_acc = df['metrics/accuracy_top1'].max()
                best_epoch = df.loc[df['metrics/accuracy_top1'].idxmax(), 'epoch']
                print(f"  • Best Accuracy: {best_acc:.4f} (Epoch {int(best_epoch)})")

        # Create visualization
        plt.figure(figsize=(16, 6))
        
        # Plot 1: Accuracy
        plt.subplot(1, 3, 1)
        if 'metrics/accuracy_top1' in df.columns:
            plt.plot(df['epoch'], df['metrics/accuracy_top1'], 'b-', linewidth=2, label='Top-1 Accuracy')
        if 'metrics/accuracy_top5' in df.columns:
            plt.plot(df['epoch'], df['metrics/accuracy_top5'], 'g--', linewidth=2, label='Top-5 Accuracy')
        plt.title('Model Accuracy', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 2: Loss
        plt.subplot(1, 3, 2)
        if 'train/loss' in df.columns:
            plt.plot(df['epoch'], df['train/loss'], 'r-', linewidth=2, label='Training Loss')
        if 'val/loss' in df.columns:
            plt.plot(df['epoch'], df['val/loss'], 'orange', linewidth=2, label='Validation Loss')
        plt.title('Model Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot 3: Learning Rate
        plt.subplot(1, 3, 3)
        lr_cols = [col for col in df.columns if 'lr' in col.lower()]
        for i, col in enumerate(lr_cols):
            plt.plot(df['epoch'], df[col], linewidth=2, label=col)
        plt.title('Learning Rate', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.yscale('log')  # Log scale for learning rate
        
        plt.tight_layout()
        
        # Save the plot
        plot_path = os.path.join(DESTINATION_PATH, 'training_analysis.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"\n📊 Training analysis saved to: {plot_path}")
        plt.show()
        
        # Check for model weights
        weights_dir = os.path.join(os.path.dirname(csv_file), 'weights')
        if os.path.exists(weights_dir):
            weights_files = os.listdir(weights_dir)
            print(f"\n🎯 Model weights saved:")
            for weight_file in weights_files:
                weight_path = os.path.join(weights_dir, weight_file)
                print(f"  • {weight_path}")
        
        print(f"\n✅ Analysis complete!")
        
    except Exception as e:
        print(f"❌ Analysis failed: {str(e)}")
        traceback.print_exc()

# ========== 🏁 Main Training Pipeline ==========
def main():
    """Main training pipeline"""
    try:
        print("="*70)
        print("🚀 YOLOv8 RICE CLASSIFICATION TRAINING PIPELINE")
        print("="*70)

        # Step 1: Create dataset
        print("\n📁 STEP 1: Creating YOLO Dataset Structure")
        print("-" * 50)
        classes, train_count, val_count = create_yolo_dataset()
        print(f"\n✅ Dataset ready!")
        print(f"  • Classes: {len(classes)}")
        print(f"  • Training images: {train_count:,}")
        print(f"  • Validation images: {val_count:,}")
        print(f"  • Total images: {train_count + val_count:,}")

        # Step 2: Train model
        print(f"\n🚀 STEP 2: Training YOLOv8 Model")
        print("-" * 50)
        results, results_dir = train_yolo_model()
        
        if results is not None:
            print(f"\n✅ Training successful!")
            
            # Step 3: Analyze results
            print(f"\n📊 STEP 3: Analyzing Results")
            print("-" * 50)
            analyze_results(results_dir)
            
        else:
            print(f"\n❌ Training failed!")

        print(f"\n🎉 Pipeline completed!")
        print("="*70)

    except Exception as e:
        print(f"\n💥 Pipeline failed with error: {str(e)}")
        traceback.print_exc()
        
        print(f"\n🔧 Troubleshooting Tips:")
        print("1. Check if source dataset path exists and contains class folders")
        print("2. Ensure sufficient disk space for dataset copying")
        print("3. Try reducing batch size if memory issues occur")
        print("4. Check file permissions on source and destination folders")

if __name__ == "__main__":
    main()
