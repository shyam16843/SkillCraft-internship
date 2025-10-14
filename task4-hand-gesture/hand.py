import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, TensorBoard
from tensorflow.keras.applications import MobileNetV2
from sklearn.metrics import classification_report, confusion_matrix
from PIL import Image
import tensorflow as tf
import mediapipe as mp

# ----- PARAMETERS -----
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS_BASE = 15
EPOCHS_FINE = 10
train_dir = r"D:\SkillCraft-internship\task4-hand-gesture\leapGestRecog\train"
val_dir = r"D:\SkillCraft-internship\task4-hand-gesture\leapGestRecog\val"
test_dir = r"D:\SkillCraft-internship\task4-hand-gesture\leapGestRecog\test"
MODEL_SAVE_PATH = "gesture_model_improved.h5"
MISCLASSIFIED_DIR = "misclassified_samples"

def build_generators():
    train_datagen = ImageDataGenerator(
        rescale=1./255, rotation_range=30, width_shift_range=0.2,
        height_shift_range=0.2, zoom_range=0.3, shear_range=0.2,
        brightness_range=[0.6, 1.4], horizontal_flip=True,
        vertical_flip=True, fill_mode='nearest'
    )
    val_datagen = ImageDataGenerator(rescale=1./255)
    test_datagen = ImageDataGenerator(rescale=1./255)
    train_gen = train_datagen.flow_from_directory(
        train_dir, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode='categorical', color_mode='rgb'
    )
    val_gen = val_datagen.flow_from_directory(
        val_dir, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode='categorical', color_mode='rgb'
    )
    test_gen = test_datagen.flow_from_directory(
        test_dir, target_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE,
        class_mode='categorical', color_mode='rgb', shuffle=False
    )
    return train_gen, val_gen, test_gen

def build_model(num_classes):
    base_model = MobileNetV2(
        weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model.trainable = False
    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        BatchNormalization(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        BatchNormalization(),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model, base_model

def plot_history(history, history_finetune=None):
    if history_finetune:
        for key in history.history:
            history.history[key] += history_finetune.history.get(key, [])
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='orange')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss', color='blue')
    plt.plot(history.history['val_loss'], label='Validation Loss', color='orange')
    plt.title('Model Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.suptitle('Training and Validation Metrics', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', y=1.05)
    plt.show()

def save_misclassified_samples(test_gen, y_pred, y_true, labels):
    os.makedirs(MISCLASSIFIED_DIR, exist_ok=True)
    filenames = test_gen.filenames
    for i, (pred, true) in enumerate(zip(y_pred, y_true)):
        if pred != true:
            img_path = os.path.join(test_gen.directory, filenames[i])
            img = Image.open(img_path)
            true_label = labels[true]
            pred_label = labels[pred]
            save_name = f"{i}_true_{true_label}_pred_{pred_label}.jpg"
            img.save(os.path.join(MISCLASSIFIED_DIR, save_name))

def run_webcam_inference_with_hand_crop(model, inv_class_indices):
    mp_hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1)
    cap = cv2.VideoCapture(0)
    print("Press 'q' to exit.")
    margin = 40  # Increased margin for robust palm capture
    while True:
        ret, frame = cap.read()
        if not ret: break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = mp_hands.process(rgb_frame)

        h, w, _ = frame.shape
        if results.multi_hand_landmarks and results.multi_handedness:
            landmarks = results.multi_hand_landmarks[0].landmark
            x_min = min([l.x for l in landmarks]) * w
            x_max = max([l.x for l in landmarks]) * w
            y_min = min([l.y for l in landmarks]) * h
            y_max = max([l.y for l in landmarks]) * h

            x_min, x_max = int(max(x_min - margin, 0)), int(min(x_max + margin, w))
            y_min, y_max = int(max(y_min - margin, 0)), int(min(y_max + margin, h))
            hand_box = frame[y_min:y_max, x_min:x_max]

            color_box = (255, 0, 0)
            cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), color_box, 2)

            if hand_box.shape[0] > 0 and hand_box.shape[1] > 0:
                crop_resized = cv2.resize(hand_box, (IMG_SIZE, IMG_SIZE))
                # Show the cropped region for debugging.
                cv2.imshow("Hand Crop", crop_resized)
                hand_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)
                hand_rgb = hand_rgb.astype(np.float32) / 255.0
                hand_input = np.expand_dims(hand_rgb, axis=0)
                prediction = model.predict(hand_input)
                proba = prediction[0]
                pred_class = np.argmax(proba)
                pred_label = inv_class_indices.get(pred_class, "Unknown")
                # Print class probabilities for debug
                print([(inv_class_indices[i], round(float(prob), 3)) for i, prob in enumerate(proba)])
                cv2.putText(frame, f"Gesture: {pred_label}", (x_min, y_min-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "No Hand Detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow('Hand Gesture Recognition', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()

def main(train=True, finetune=True, evaluate=True, save_errors=True, plot=True, webcam=True):
    train_gen, val_gen, test_gen = build_generators()
    NUM_CLASSES = len(train_gen.class_indices)
    labels = list(train_gen.class_indices.keys())
    if train:
        model, base_model = build_model(NUM_CLASSES)
        early_stop = EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7)
        tensorboard_callback = TensorBoard(log_dir="./logs", histogram_freq=1)

        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS_BASE,
            callbacks=[early_stop, reduce_lr, tensorboard_callback],
            verbose=2
        )

        if finetune:
            base_model.trainable = True
            for layer in base_model.layers[:-10]:
                layer.trainable = False
            model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2e-5),
                          loss='categorical_crossentropy', metrics=['accuracy'])
            history_finetune = model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=EPOCHS_FINE,
                callbacks=[early_stop, reduce_lr, tensorboard_callback],
                verbose=2
            )
            if plot:
                plot_history(history, history_finetune)
        else:
            if plot:
                plot_history(history)

        model.save(MODEL_SAVE_PATH)
    else:
        model = load_model(MODEL_SAVE_PATH)

    if evaluate:
        loss, acc = model.evaluate(test_gen, verbose=2)
        print(f"Test accuracy: {acc*100:.2f}%")
        preds = model.predict(test_gen, verbose=1)
        y_pred = np.argmax(preds, axis=1)
        y_true = test_gen.classes
        print(classification_report(y_true, y_pred, target_names=labels))
        if plot:
            plot_confusion_matrix(y_true, y_pred, labels)
        if save_errors:
            save_misclassified_samples(test_gen, y_pred, y_true, labels)

    if webcam:
        inv_class_indices = {v: k for k, v in train_gen.class_indices.items()}
        run_webcam_inference_with_hand_crop(model, inv_class_indices)

if __name__ == "__main__":
    main(train=True, finetune=True, evaluate=True, save_errors=True, plot=True, webcam=True)
