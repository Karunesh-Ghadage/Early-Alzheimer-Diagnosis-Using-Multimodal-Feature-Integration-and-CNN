import os
import numpy as np
import pandas as pd
import tensorflow as tf
import cv2
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.models import save_model

# Save the trained model (call this after training, or now if model is already trained)

from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# === Paths ===
data_dir = "split"
train_dir = os.path.join(data_dir, "train")
val_dir = os.path.join(data_dir, "val")

# === Load raw datasets for class names
train_ds_raw = tf.keras.utils.image_dataset_from_directory(train_dir, image_size=(224, 224), batch_size=32)
val_ds_raw = tf.keras.utils.image_dataset_from_directory(val_dir, image_size=(224, 224), batch_size=32)
class_names = val_ds_raw.class_names

# === Prefetch
autotune = tf.data.AUTOTUNE
train_ds = train_ds_raw.prefetch(buffer_size=autotune)
val_ds = val_ds_raw.prefetch(buffer_size=autotune)

# === Build EfficientNetB0 model
base_model = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
base_model.trainable = False  # Freeze base layers

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(len(class_names), activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=output)

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# === Train
model.fit(train_ds, validation_data=val_ds, epochs=5)

# === Evaluation
print("[INFO] Evaluating on validation set...")
y_true, y_pred, file_paths = [], [], []

for batch_images, batch_labels in val_ds:
    preds = model.predict(batch_images)
    y_true.extend(batch_labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

print("\n[RESULTS] Classification Report:")
print(classification_report(y_true, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_true, y_pred))
print(f"Accuracy: {accuracy_score(y_true, y_pred):.4f}")

# === Save predictions for fusion
print("[INFO] Saving MRI prediction probabilities for fusion...")
mri_probs = model.predict(val_ds)

for label in os.listdir(val_dir):
    class_folder = os.path.join(val_dir, label)
    if os.path.isdir(class_folder):
        for fname in os.listdir(class_folder):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                file_paths.append(os.path.join(class_folder, fname))

ids = [os.path.splitext(os.path.basename(p))[0].lower() for p in file_paths]

df_mri = pd.DataFrame(mri_probs, columns=[
    "prob_nondemented", "prob_very_mild", "prob_mild", "prob_moderate"
])
df_mri["id"] = ids
df_mri.to_csv("mri_probs.csv", index=False)
print("[✅ DONE] MRI model evaluation and probability export complete.")


# === Grad-CAM
def get_gradcam(model, image, class_idx):
    conv_layer = model.get_layer("top_conv")  # EfficientNetB0's last conv layer
    grad_model = tf.keras.Model(inputs=model.input, outputs=[conv_layer.output, model.output])
    
    with tf.GradientTape() as tape:
        conv_output, prediction = grad_model(tf.expand_dims(image, 0))
        loss = prediction[:, class_idx]
    
    grads = tape.gradient(loss, conv_output)[0]
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    conv_output = conv_output[0]
    heatmap = tf.reduce_sum(pooled_grads * conv_output, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
    return cv2.resize(heatmap.numpy(), (224, 224))

# === Grad-CAM Visualization
print("[INFO] Generating Grad-CAM for one sample...")
for images, labels in val_ds.take(1):
    raw_img = images[0].numpy().astype("uint8")
    true_class = labels[0].numpy()
    img_preprocessed = tf.keras.applications.efficientnet.preprocess_input(raw_img)

    pred = model.predict(tf.expand_dims(img_preprocessed, 0))
    pred_class = np.argmax(pred[0])

    print(f"[INFO] Actual class: {class_names[true_class]}")
    print(f"[INFO] Predicted class: {class_names[pred_class]}")

    heatmap = get_gradcam(model, img_preprocessed, pred_class)

    gray_img = cv2.cvtColor(raw_img, cv2.COLOR_RGB2GRAY)
    gray_img_3ch = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2RGB)

    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(gray_img_3ch, 0.6, heatmap_colored, 0.4, 0)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(gray_img, cmap='gray')
    plt.title(f"Original Grayscale MRI\nActual: {class_names[true_class]}")
    plt.axis('off')

    plt.subplot(1, 2, 2)
    plt.imshow(overlay)
    plt.title(f"Grad-CAM\nPredicted: {class_names[pred_class]}")
    plt.axis('off')

    plt.tight_layout()
    plt.savefig("gradcam_overlay_grayscale.png")
    plt.show()
    break

# Save weights only (bypasses serialization issues)
model.save_weights("mymodel_weights.h5")
print("[✅] Saved model weights to mymodel_weights.h5")

