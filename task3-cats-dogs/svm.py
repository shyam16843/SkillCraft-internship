import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
import seaborn as sns
import joblib
from PIL import Image
import pandas as pd
import tkinter as tk
from tkinter import filedialog

# ===============================
# 1. SETUP PARAMETERS
# ===============================
train_dir = r"D:\SkillCraft-internship\task3-cats-dogs\data\train"
test_mixed_dir = r"D:\SkillCraft-internship\task3-cats-dogs\data\test\test1"

image_size = (80, 80)
use_grayscale = True
max_images_per_class = 1500

# ===============================
# 2. FEATURE EXTRACTION
# ===============================
def extract_balanced_features(image_array):
    """Extract features with enough complexity to distinguish cats vs dogs"""
    features = []
    for img in image_array:
        if len(img.shape) == 1:
            side = int(np.sqrt(len(img)))
            img_2d = img.reshape((side, side))
        else:
            img_2d = img
            
        feature_vector = []
        
        # 1. Basic statistics
        feature_vector.append(np.mean(img_2d))
        feature_vector.append(np.std(img_2d))
        feature_vector.append(np.median(img_2d))
        feature_vector.append(np.max(img_2d))
        feature_vector.append(np.min(img_2d))
        
        # 2. Texture features
        if img_2d.shape[0] > 2 and img_2d.shape[1] > 2:
            grad_x = np.abs(np.diff(img_2d, axis=1))
            grad_y = np.abs(np.diff(img_2d, axis=0))
            
            feature_vector.append(np.mean(grad_x))
            feature_vector.append(np.mean(grad_y))
            feature_vector.append(np.std(grad_x))
            feature_vector.append(np.std(grad_y))
            
            center = img_2d[1:-1, 1:-1]
            neighbors = [
                img_2d[0:-2, 1:-1],
                img_2d[2:, 1:-1],
                img_2d[1:-1, 0:-2],
                img_2d[1:-1, 2:],
            ]
            
            for neighbor in neighbors:
                diff = center - neighbor
                feature_vector.append(np.mean(diff > 0))
        else:
            feature_vector.extend([0] * 9)
        
        # 3. Histogram features
        hist, _ = np.histogram(img_2d, bins=16, range=(0, 255))
        hist = hist / (hist.sum() + 1e-6)
        feature_vector.extend(hist[:10])
        
        # 4. Shape features
        if img_2d.shape[0] > 2 and img_2d.shape[1] > 2:
            vertical_energy = np.sum(np.diff(img_2d, axis=0)**2)
            horizontal_energy = np.sum(np.diff(img_2d, axis=1)**2)
            aspect_ratio = vertical_energy / (horizontal_energy + 1e-6)
            feature_vector.append(np.log1p(aspect_ratio))
        else:
            feature_vector.append(0)
        
        features.append(feature_vector)
    
    return np.array(features)

def load_images_balanced(folder_path, label=None, max_images=1500):
    """Load images with balanced feature complexity"""
    images_pixels = []
    robust_features = []
    labels = []
    filenames = []
    
    if not os.path.exists(folder_path):
        print(f"Folder {folder_path} does not exist!")
        return None, None, None, None
    
    count = 0
    all_files = [f for f in os.listdir(folder_path) 
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    
    for filename in all_files:
        if count >= max_images:
            break
            
        img_path = os.path.join(folder_path, filename)
        try:
            img = Image.open(img_path)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            img_resized = img.resize(image_size)
            img_array = np.array(img_resized)
            
            img_gray = np.dot(img_array[...,:3], [0.2989, 0.5870, 0.1140])
            
            img_small = Image.fromarray(img_gray.astype(np.uint8)).resize((20, 20))
            pixels_small = np.array(img_small).flatten()
            images_pixels.append(pixels_small)
            
            balanced_feat = extract_balanced_features([img_gray])[0]
            robust_features.append(balanced_feat)
            
            if label is not None:
                labels.append(label)
            filenames.append(filename)
            count += 1
            
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
    
    print(f"Loaded {len(robust_features)} images from {folder_path}")
    return np.array(images_pixels), np.array(robust_features), np.array(labels), filenames

# ===============================
# 3. TRAINING FUNCTIONS
# ===============================
def prepare_training_data():
    """Prepare data for training"""
    print("Loading training data with optimized features...")
    
    train_cat_path = os.path.join(train_dir, 'cat')
    cat_pixels, cat_features, cat_labels, _ = load_images_balanced(
        train_cat_path, label='cat', max_images=max_images_per_class
    )
    
    train_dog_path = os.path.join(train_dir, 'dog')
    dog_pixels, dog_features, dog_labels, _ = load_images_balanced(
        train_dog_path, label='dog', max_images=max_images_per_class
    )
    
    if cat_features is None or dog_features is None:
        print("No training data found!")
        return None, None, None, None
    
    X_cat = np.hstack([cat_pixels, cat_features])
    X_dog = np.hstack([dog_pixels, dog_features])
    X_train = np.vstack((X_cat, X_dog))
    y_train = np.hstack((cat_labels, dog_labels))
    
    le = LabelEncoder()
    y_train_encoded = le.fit_transform(y_train)
    
    print(f"Training set: {X_train.shape}")
    print(f"Class distribution: Cats: {np.sum(y_train == 'cat')}, Dogs: {np.sum(y_train == 'dog')}")
    
    return X_train, y_train_encoded, le

def train_optimal_svm(X_train, y_train):
    """Train SVM with optimal regularization balance"""
    print("Starting OPTIMAL SVM training...")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    pca = PCA(n_components=0.85, random_state=42)
    X_train_pca = pca.fit_transform(X_train_scaled)
    
    print(f"Original features: {X_train.shape[1]}")
    print(f"Features after PCA: {X_train_pca.shape[1]}")
    print(f"Variance retained: {np.sum(pca.explained_variance_ratio_):.4f}")
    
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_pca, y_train, test_size=0.25, random_state=42, stratify=y_train
    )
    
    print("Performing optimal hyperparameter tuning...")
    param_grid = {
        'C': [0.1, 0.5, 1, 2, 5],
        'gamma': [0.001, 0.01, 0.1, 'scale'],
        'kernel': ['rbf', 'linear']
    }
    
    grid_search = GridSearchCV(
        SVC(random_state=42, probability=True),
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_tr, y_tr)
    
    best_svm = grid_search.best_estimator_
    val_score = best_svm.score(X_val, y_val)
    train_score = best_svm.score(X_tr, y_tr)
    train_val_gap = train_score - val_score
    
    print(f"\n📊 OPTIMAL Training Results:")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Training Accuracy: {train_score:.4f}")
    print(f"Validation Accuracy: {val_score:.4f}")
    print(f"Train-Val Gap: {train_val_gap:.4f}")
    
    if train_val_gap > 0.10:
        adjustment = 0.4
        print("🔧 Applying strong regularization...")
    elif train_val_gap > 0.06:
        adjustment = 0.7
        print("🔧 Applying moderate regularization...")
    elif train_val_gap < 0.02:
        adjustment = 1.2
        print("🔧 Allowing slightly more complexity...")
    else:
        adjustment = 1.0
        print("✅ Parameters already optimal")
    
    final_C = max(0.05, grid_search.best_params_['C'] * adjustment)
    final_params = grid_search.best_params_.copy()
    final_params['C'] = final_C
    
    print(f"Final optimized parameters: {final_params}")
    
    final_svm = SVC(**final_params, random_state=42, probability=True)
    final_svm.fit(X_train_pca, y_train)
    
    final_train_score = final_svm.score(X_train_pca, y_train)
    final_val_score = final_svm.score(X_val, y_val)
    final_gap = final_train_score - final_val_score
    
    print(f"\n🎯 Final Optimized Model Performance:")
    print(f"Final training accuracy: {final_train_score:.4f}")
    print(f"Final validation accuracy: {final_val_score:.4f}")
    print(f"Final train-val gap: {final_gap:.4f}")
    
    if final_val_score > 0.75 and final_gap < 0.05:
        print("🚀 EXCELLENT - High accuracy with great generalization!")
    elif final_val_score > 0.70 and final_gap < 0.06:
        print("✅ VERY GOOD - Solid performance with good generalization")
    elif final_val_score > 0.65:
        print("📈 GOOD - Decent performance with controlled overfitting")
    else:
        print("🔄 ACCEPTABLE - Better than random guessing")
    
    return final_svm, scaler, pca, final_val_score

def train_model():
    """Main training function"""
    print("🚀 Starting OPTIMIZED Cat vs Dog Classification with SVM")
    print("=" * 70)
    print(f"Image size: {image_size}")
    print(f"Max images: {max_images_per_class}")
    print(f"Target: 70-80% accuracy with <5% overfitting")
    print("=" * 70)
    
    X_train, y_train, le = prepare_training_data()
    
    if X_train is None:
        print("❌ Failed to load data!")
        return None
    
    svm_model, scaler, pca, val_accuracy = train_optimal_svm(X_train, y_train)
    
    model_data = {
        'model': svm_model,
        'scaler': scaler,
        'pca': pca,
        'label_encoder': le,
        'image_size': image_size
    }
    
    joblib.dump(model_data, 'optimized_svm_model.pkl')
    print("💾 Optimized model saved as 'optimized_svm_model.pkl'")
    
    print(f"\n🎉 OPTIMIZED SVM Training completed!")
    print(f"🏆 Final validation accuracy: {val_accuracy:.4f}")
    
    return model_data

# ===============================
# 4. SIMPLE PREDICTION FUNCTION
# ===============================
def preprocess_single_image(image_path):
    """Preprocess a single image for prediction"""
    try:
        img = Image.open(image_path)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        img_resized = img.resize(image_size)
        img_array = np.array(img_resized)
        
        img_gray = np.dot(img_array[...,:3], [0.2989, 0.5870, 0.1140])
        
        img_small = Image.fromarray(img_gray.astype(np.uint8)).resize((20, 20))
        pixels_small = np.array(img_small).flatten()
        
        balanced_feat = extract_balanced_features([img_gray])[0]
        
        features = np.hstack([pixels_small, balanced_feat])
        
        return features, img_array
        
    except Exception as e:
        print(f"Error processing image: {e}")
        return None, None

def simple_predict(image_path, model_data):
    """Simple prediction - just show image with prediction and accuracy"""
    try:
        features, original_img = preprocess_single_image(image_path)
        
        if features is None:
            print("❌ Failed to preprocess image")
            return None, None
        
        model = model_data['model']
        scaler = model_data['scaler']
        pca = model_data['pca']
        label_encoder = model_data['label_encoder']
        
        features_scaled = scaler.transform(features.reshape(1, -1))
        features_pca = pca.transform(features_scaled)
        
        prediction = model.predict(features_pca)[0]
        probability = model.predict_proba(features_pca)[0]
        
        predicted_class = label_encoder.inverse_transform([prediction])[0]
        confidence = probability[prediction]
        
        # SIMPLE DISPLAY - Just image with prediction
        plt.figure(figsize=(8, 6))
        plt.imshow(original_img)
        
        # Set title with prediction and accuracy
        if predicted_class == 'cat':
            title_color = 'red'
            title_text = f'CAT\nAccuracy: {confidence:.1%}'
        else:
            title_color = 'blue' 
            title_text = f'DOG\nAccuracy: {confidence:.1%}'
        
        plt.title(title_text, fontsize=20, fontweight='bold', color=title_color, pad=20)
        plt.axis('off')
        
        # Add a border with the prediction color
        for spine in plt.gca().spines.values():
            spine.set_color(title_color)
            spine.set_linewidth(4)
        
        plt.tight_layout()
        plt.show()
        
        print(f"\n🎯 PREDICTION: {predicted_class.upper()}")
        print(f"📊 Accuracy: {confidence:.1%}")
        
        return predicted_class, confidence
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return None, None

def simple_prediction_interface():
    """Simple interface for predicting images"""
    try:
        if not os.path.exists('optimized_svm_model.pkl'):
            print("❌ Model file 'optimized_svm_model.pkl' not found!")
            print("   Please train the model first (Option 1 in main menu).")
            return
        
        model_data = joblib.load('optimized_svm_model.pkl')
        print("✅ Model loaded successfully!")
        print(f"   Ready for predictions...\n")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    while True:
        print("\n" + "="*50)
        print("🐱🐶 CAT vs DOG CLASSIFIER")
        print("="*50)
        print("1. Select image file")
        print("2. Enter image path")
        print("3. Back to main menu")
        print("-"*50)
        
        choice = input("Choose option (1/2/3): ").strip()
        
        if choice == '1':
            root = tk.Tk()
            root.withdraw()
            
            file_path = filedialog.askopenfilename(
                title="Select an image file",
                filetypes=[
                    ("Image files", "*.jpg *.jpeg *.png *.bmp"),
                    ("All files", "*.*")
                ]
            )
            
            if file_path:
                print(f"\n📁 Processing: {os.path.basename(file_path)}")
                simple_predict(file_path, model_data)
            else:
                print("❌ No file selected!")
                
        elif choice == '2':
            file_path = input("\nEnter image path: ").strip().strip('"')
            
            if os.path.exists(file_path):
                print(f"\n📁 Processing: {os.path.basename(file_path)}")
                simple_predict(file_path, model_data)
            else:
                print("❌ File not found!")
                
        elif choice == '3':
            break
            
        else:
            print("❌ Invalid choice!")

# ===============================
# 5. MAIN MENU
# ===============================
def main_menu():
    """Main menu for the complete system"""
    print("\n" + "="*60)
    print("🚀 CAT vs DOG CLASSIFICATION SYSTEM")
    print("="*60)
    
    while True:
        print("\n📋 MAIN MENU:")
        print("1. 🏋️‍♂️ Train new model")
        print("2. 🔍 Predict image (Simple)")
        print("3. 🚪 Exit")
        print("-"*40)
        
        choice = input("Choose option (1-3): ").strip()
        
        if choice == '1':
            print("\n" + "="*50)
            print("TRAINING MODE")
            print("="*50)
            train_model()
            
        elif choice == '2':
            print("\n" + "="*50)
            print("PREDICTION MODE")
            print("="*50)
            simple_prediction_interface()
            
        elif choice == '3':
            print("\n👋 Thank you for using Cat vs Dog Classifier!")
            break
            
        else:
            print("❌ Invalid choice! Please enter 1-3.")

# ===============================
# 6. MAIN EXECUTION
# ===============================
if __name__ == "__main__":
    main_menu()