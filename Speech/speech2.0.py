import os
import glob
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import RobertaTokenizer, RobertaModel

# Set random seed
torch.manual_seed(42)
np.random.seed(42)

# Paths
BASE_DIR = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data"
TRAIN_CC_AUDIO = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//Full_wave_enhanced_audio//cc"
TRAIN_CD_AUDIO = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//Full_wave_enhanced_audio//cd"
TEST_AUDIO_DIR = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//test//Full_wave_enhanced_audio"
TRAIN_CC_META = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//cc_meta_data.txt"
TRAIN_CD_META = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//cd_meta_data.txt"
TRAIN_CC_TXT = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//transcription//cc"
TRAIN_CD_TXT = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//train//transcription//cd"
TEST_TXT = "C://Users//karuk//Downloads//Speech//ADReSS-IS2020-data//test//transcription"
GROUND_TRUTH_PATH = "actual_test_results.txt"
OUTPUT_FILE = "audio_test_predictions.txt"

SAMPLE_RATE = 16000
N_MFCC = 13
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("[INFO] Loading RoBERTa model...")
tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
roberta = RobertaModel.from_pretrained("roberta-base").to(DEVICE)
roberta.eval()

# === Feature Extraction ===
def extract_audio_features(audio_path):
    try:
        y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)

        # Prosodic features
        pitch, _ = librosa.piptrack(y=y, sr=sr)
        energy = librosa.feature.rms(y=y)

        pitch_mean = pitch[pitch > 0].mean() if np.any(pitch > 0) else 0
        pitch_std = pitch[pitch > 0].std() if np.any(pitch > 0) else 0
        energy_mean = energy.mean()
        energy_std = energy.std()

        return np.concatenate([
            mfcc.mean(axis=1), mfcc.std(axis=1),
            delta.mean(axis=1), delta.std(axis=1),
            delta2.mean(axis=1), delta2.std(axis=1),
            [pitch_mean, pitch_std, energy_mean, energy_std]
        ])
    except:
        return np.zeros(82)

def extract_text_features(text):
    if not text:
        return np.zeros(768)
    tokens = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    tokens = {k: v.to(DEVICE) for k, v in tokens.items()}
    with torch.no_grad():
        outputs = roberta(**tokens)
    return outputs.last_hidden_state[:, 0, :].cpu().numpy().flatten()

def extract_multimodal_features(audio_path, text):
    return np.concatenate([extract_audio_features(audio_path), extract_text_features(text)])

def read_metadata(path, label):
    data = []
    with open(path, "r") as f:
        for line in f:
            if line.lower().startswith("id"): continue
            parts = line.strip().split()
            if parts:
                data.append((parts[0].lower(), label))
    return data

print("[INFO] Reading metadata...")
cc_labels = read_metadata(TRAIN_CC_META, 0)
cd_labels = read_metadata(TRAIN_CD_META, 1)
labels_df = pd.DataFrame(cc_labels + cd_labels, columns=["id", "label"])

print("[INFO] Indexing files...")
train_audio_map = {
    os.path.splitext(f)[0].lower(): os.path.join(TRAIN_CC_AUDIO, f)
    for f in os.listdir(TRAIN_CC_AUDIO) if f.endswith(".wav")
}
train_audio_map.update({
    os.path.splitext(f)[0].lower(): os.path.join(TRAIN_CD_AUDIO, f)
    for f in os.listdir(TRAIN_CD_AUDIO) if f.endswith(".wav")
})

train_transcript_map = {}
for path in glob.glob(os.path.join(TRAIN_CC_TXT, "*.cha")) + glob.glob(os.path.join(TRAIN_CD_TXT, "*.cha")):
    pid = os.path.splitext(os.path.basename(path))[0].lower()
    with open(path, "r", encoding="utf-8") as f:
        text = " ".join([line[5:].strip() for line in f if line.startswith("*PAR:")])
        train_transcript_map[pid] = text

print("[INFO] Extracting features...")
X, y = [], []
for _, row in labels_df.iterrows():
    pid = row["id"]
    if pid in train_audio_map:
        features = extract_multimodal_features(train_audio_map[pid], train_transcript_map.get(pid, ""))
        X.append(features)
        y.append(row["label"])

X = np.array(X)
y = np.array(y)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# === MLP Classifier ===
class MLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2)
        )
    def forward(self, x):
        return self.model(x)

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train = torch.tensor(X_train, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
X_val = torch.tensor(X_val, dtype=torch.float32).to(DEVICE)
y_val = torch.tensor(y_val, dtype=torch.long).to(DEVICE)

mlp = MLP(X.shape[1]).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(mlp.parameters(), lr=1e-3)

print("[INFO] Training MLP with early stopping...")
best_acc = 0
patience = 5
patience_counter = 0
for epoch in range(50):
    mlp.train()
    optimizer.zero_grad()
    output = mlp(X_train)
    loss = criterion(output, y_train)
    loss.backward()
    optimizer.step()

    mlp.eval()
    with torch.no_grad():
        val_preds = mlp(X_val).argmax(dim=1)
        acc = accuracy_score(y_val.cpu(), val_preds.cpu())
    print(f"Epoch {epoch+1} - Loss: {loss.item():.4f} - Val Acc: {acc:.4f}")

    if acc > best_acc:
        best_acc = acc
        best_model_state = mlp.state_dict()
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print("[EARLY STOP] No improvement.")
            break

mlp.load_state_dict(best_model_state)

# === Inference on Test Set ===
print("[INFO] Inference on test set...")
test_audio_map = {
    os.path.splitext(f)[0].lower(): os.path.join(TEST_AUDIO_DIR, f)
    for f in os.listdir(TEST_AUDIO_DIR) if f.endswith(".wav")
}

test_transcript_map = {}
for path in glob.glob(os.path.join(TEST_TXT, "*.cha")):
    pid = os.path.splitext(os.path.basename(path))[0].lower()
    with open(path, "r", encoding="utf-8") as f:
        text = " ".join([line[5:].strip() for line in f if line.startswith("*PAR:")])
        test_transcript_map[pid] = text

X_test, test_ids = [], []
for pid, path in test_audio_map.items():
    features = extract_multimodal_features(path, test_transcript_map.get(pid, ""))
    if features.size > 0:
        X_test.append(features)
        test_ids.append(pid.lower())

X_test = scaler.transform(np.array(X_test))
with torch.no_grad():
    logits = mlp(torch.tensor(X_test, dtype=torch.float32).to(DEVICE))
    probs = torch.softmax(logits, dim=1).cpu().numpy()
    preds = np.argmax(probs, axis=1)

# Save predictions
print("[INFO] Saving speech prediction probabilities to speech_probs.csv")
df_speech = pd.DataFrame({
    "id": test_ids,
    "prob_0_speech": probs[:, 0],
    "prob_1_speech": probs[:, 1],
})
df_speech.to_csv("speech_probs.csv", index=False)

with open(OUTPUT_FILE, "w") as f:
    for pid, pred in zip(test_ids, preds):
        f.write(f"{pid.upper()};{pred}\n")

print("[✅ DONE] Speech model prediction + probability export complete.")

# === Evaluation ===
if os.path.exists(GROUND_TRUTH_PATH):
    print(f"[INFO] Evaluating against {GROUND_TRUTH_PATH}...")
    df_true = pd.read_csv(GROUND_TRUTH_PATH, sep=";", header=0, names=["id", "label"])
    df_pred = pd.DataFrame(zip(test_ids, preds), columns=["id", "predicted"])

    df_true["id"] = df_true["id"].str.strip().str.lower()
    df_pred["id"] = df_pred["id"].str.strip().str.lower()

    df_eval = pd.merge(df_true, df_pred, on="id")
    if df_eval.empty:
        print("[ERROR] No matching IDs between predictions and ground truth!")
    else:
        print("\n[RESULTS] Classification Report:")
        print(classification_report(df_eval["label"], df_eval["predicted"]))
        print("Confusion Matrix:")
        print(confusion_matrix(df_eval["label"], df_eval["predicted"]))
        print(f"Accuracy: {accuracy_score(df_eval['label'], df_eval['predicted']):.4f}")
else:
    print("[INFO] Ground truth file not found. Skipping evaluation.")
