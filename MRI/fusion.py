import os
import pandas as pd
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input
import matplotlib.image as mpimg

# === Rebuild EfficientNetB0 model (to match mri.py) ===
input_tensor = tf.keras.Input(shape=(224, 224, 3))
base_model = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=input_tensor)
base_model.trainable = False
x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.5)(x)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(4, activation="softmax")(x)
model = Model(inputs=input_tensor, outputs=output)

# === Load trained weights ===
model.load_weights("mymodel_weights.h5")
print("[INFO] Loaded EfficientNetB0 weights into fusion model.")

# === Load speech and MRI predictions ===
speech_df = pd.read_csv("C://Users//karuk//Downloads//Speech//speech_probs.csv")
mri_df = pd.read_csv("C://Users//karuk//Downloads//MRI//mri_probs.csv")

speech_df["predicted_class"] = (speech_df["prob_1_speech"] > speech_df["prob_0_speech"]).astype(int)

# === Perform Fusion: Pipeline Logic ===
final_preds = []
for _, row in speech_df.iterrows():
    pid = row["id"]
    speech_pred = row["predicted_class"]

    if speech_pred == 0:
        final_preds.append((pid, "nondemented"))
    else:
        mri_row = mri_df[mri_df["id"] == pid]
        if not mri_row.empty:
            mri_probs = mri_row.iloc[0][["prob_nondemented", "prob_very_mild", "prob_mild", "prob_moderate"]]
            subtype = mri_probs.idxmax().replace("prob_", "")
            final_preds.append((pid, subtype))
        else:
            final_preds.append((pid, "unknown"))

# === Save Final Predictions ===
df_fused = pd.DataFrame(final_preds, columns=["id", "final_prediction"])
df_fused.to_csv("fused_predictions.csv", index=False)
print("✅ Fused predictions saved to fused_predictions.csv")

# === Optional: Evaluate against ground truth ===
gt_path = "C://Users//karuk//Downloads//Speech//actual_test_results.txt"
if os.path.exists(gt_path):
    print("\n[INFO] Evaluating fused predictions against ground truth...")
    df_true = pd.read_csv(gt_path, sep=";", header=0, names=["id", "label"])
    df_true["id"] = df_true["id"].str.strip().str.lower()
    df_fused["id"] = df_fused["id"].str.strip().str.lower()

    df_fused["binary_pred"] = df_fused["final_prediction"].map(lambda x: 0 if x == "nondemented" else 1)
    df_eval = pd.merge(df_true, df_fused, on="id")

    if df_eval.empty:
        print("❌ No matching IDs found between fused_predictions and actual_test_results.txt")
    else:
        print("\n[✅ Evaluation Results]")
        print(classification_report(df_eval["label"], df_eval["binary_pred"]))
        print("Confusion Matrix:")
        print(confusion_matrix(df_eval["label"], df_eval["binary_pred"]))
        print(f"Accuracy: {accuracy_score(df_eval['label'], df_eval['binary_pred']):.4f}")
else:
    print("⚠️ Ground truth file not found. Skipping evaluation.")

print("[INFO] Loading and displaying Grad-CAM from MRI model...")
img = mpimg.imread("gradcam_overlay_grayscale.png")
plt.imshow(img)
plt.axis('off')
plt.title("Grayscale v/s Grad-CAM")
plt.show()