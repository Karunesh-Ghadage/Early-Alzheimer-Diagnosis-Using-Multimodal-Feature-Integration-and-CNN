import os
import glob
import librosa
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# === Paths ===
TRAIN_AUDIO_DIR = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//Full_wave_enhanced_audio"
TEST_AUDIO_DIR = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//test//Full_wave_enhanced_audio"
TRAIN_CC_META = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//cc_meta_data.txt"
TRAIN_CD_META = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//cd_meta_data.txt"
GROUND_TRUTH_PATH = "actual_test_results.txt"
OUTPUT_FILE = "audio_test_predictions.txt"

SAMPLE_RATE = 16000
N_MFCC = 13

# === Feature Extraction Function ===
def extract_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
        if len(y) == 0:
            return np.zeros(50)

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        mfcc_stats = np.concatenate([
            mfcc.mean(axis=1), mfcc.std(axis=1),
            delta.mean(axis=1), delta.std(axis=1),
            delta2.mean(axis=1), delta2.std(axis=1)
        ])

        zcr = librosa.feature.zero_crossing_rate(y)[0]
        rms = librosa.feature.rms(y=y)[0]
        pitch, _ = librosa.piptrack(y=y, sr=sr)
        pitch = pitch[pitch > 0]

        prosody = [
            np.mean(zcr), np.std(zcr),
            np.mean(rms), np.std(rms),
            np.mean(pitch) if len(pitch) > 0 else 0,
            np.std(pitch) if len(pitch) > 0 else 0,
        ]

        return np.concatenate([mfcc_stats, prosody])

    except Exception as e:
        print(f"[ERROR] Could not process {audio_path}: {e}")
        return np.zeros(50)

# === Read Metadata ===
def read_metadata(path, label):
    data = []
    with open(path, "r") as f:
        for line in f:
            if line.lower().startswith("id"):
                continue
            parts = line.strip().split()
            if parts:
                subject_id = parts[0].lower()
                data.append((subject_id, label))
    return data

print("[INFO] Reading metadata files...")
cc_labels = read_metadata(TRAIN_CC_META, 0)
cd_labels = read_metadata(TRAIN_CD_META, 1)
train_labels = pd.DataFrame(cc_labels + cd_labels, columns=["id", "label"])

print("[INFO] Indexing training audio files...")
all_train_files = glob.glob(os.path.join(TRAIN_AUDIO_DIR, "**", "*.wav"), recursive=True)
train_wav_map = {
    os.path.splitext(os.path.basename(path))[0].lower(): path
    for path in all_train_files
}

# === Extract Training Features ===
print("[INFO] Extracting training features...")
X_train, y_train = [], []
for _, row in train_labels.iterrows():
    file_id = row["id"]
    label = row["label"]
    if file_id in train_wav_map:
        features = extract_features(train_wav_map[file_id])
        X_train.append(features)
        y_train.append(label)
    else:
        print(f"[WARN] File not found for ID: {file_id}")

X_train = np.array(X_train)
y_train = np.array(y_train)

if X_train.shape[0] == 0:
    raise RuntimeError("❌ No training data loaded.")

# === Normalize Features ===
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# === Hyperparameter Tuning ===
print("[INFO] Tuning Random Forest hyperparameters...")
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30, None],
    'class_weight': ['balanced', None]
}

grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid.fit(X_train, y_train)
print("[INFO] Best Params:", grid.best_params_)
clf = grid.best_estimator_

# === Predict on Test Audio ===
print("[INFO] Running inference on test audio...")
all_test_files = glob.glob(os.path.join(TEST_AUDIO_DIR, "**", "*.wav"), recursive=True)
test_wav_map = {
    os.path.splitext(os.path.basename(path))[0].lower(): path
    for path in all_test_files
}

X_test, test_ids = [], []
for file_id, path in test_wav_map.items():
    features = extract_features(path)
    X_test.append(features)
    test_ids.append(file_id.upper())

X_test = scaler.transform(np.array(X_test))
preds = clf.predict(X_test)

# === Save Predictions ===
print(f"[INFO] Saving predictions to {OUTPUT_FILE}")
with open(OUTPUT_FILE, "w") as f:
    for file_id, pred in zip(test_ids, preds):
        f.write(f"{file_id};{pred}\n")

# === Evaluate Against Ground Truth ===
# === Evaluate Against Ground Truth ===
if os.path.exists(GROUND_TRUTH_PATH):
    print(f"[INFO] Evaluating against {GROUND_TRUTH_PATH} (as ground truth)...")

    # Read and clean ground truth
    df_true = pd.read_csv(GROUND_TRUTH_PATH, sep=";", skiprows=1, header=None, names=["id", "label"])
    df_true["id"] = df_true["id"].astype(str).str.strip().str.lower()

    # Build prediction DataFrame
    df_pred = pd.DataFrame(zip(test_ids, preds), columns=["id", "predicted"])
    df_pred["id"] = df_pred["id"].astype(str).str.strip().str.lower()

    # Merge and evaluate
    df_eval = pd.merge(df_true, df_pred, on="id")

    if df_eval.empty:
        print("[ERROR] No matching IDs between predictions and ground truth!")
        print("[DEBUG] Ground truth IDs:", df_true["id"].tolist())
        print("[DEBUG] Prediction IDs:", df_pred["id"].tolist())
    else:
        print("\n[RESULTS] Classification Report:")
        print(classification_report(df_eval["label"], df_eval["predicted"]))
        print("[RESULTS] Confusion Matrix:")
        print(confusion_matrix(df_eval["label"], df_eval["predicted"]))
        print(f"[RESULTS] Accuracy: {accuracy_score(df_eval['label'], df_eval['predicted']):.4f}")
else:
    print("[INFO] Ground truth file not found. Skipping evaluation.")
