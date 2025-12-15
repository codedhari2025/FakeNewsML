import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import pickle

# ---------------------------
# 1️⃣ Load CSV safely
# ---------------------------
# Handles commas, quotes, or bad lines
try:
    df = pd.read_csv("data/train.csv", quotechar='"', on_bad_lines='skip')
except Exception as e:
    print("Error loading CSV:", e)
    exit()

# Keep only relevant columns
if 'text' not in df.columns or 'label' not in df.columns:
    raise ValueError("CSV must contain 'text' and 'label' columns")

df['text'] = df['text'].fillna('')
df['label'] = df['label']

# ---------------------------
# 2️⃣ Clean Text
# ---------------------------
def clean_text(text):
    text = str(text).lower()                       # lowercase
    text = re.sub(r'[^a-z ]', ' ', text)          # remove non-letters
    text = re.sub(r'\s+', ' ', text).strip()      # remove extra spaces
    return text

df['clean_text'] = df['text'].apply(clean_text)

# ---------------------------
# 3️⃣ Split Data
# ---------------------------
X = df['clean_text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------------------------
# 4️⃣ Vectorize Text
# ---------------------------
vectorizer = TfidfVectorizer(
    stop_words='english',
    min_df=5,
    ngram_range=(1,2)
)

X_train_vect = vectorizer.fit_transform(X_train)
X_test_vect = vectorizer.transform(X_test)

# ---------------------------
# 5️⃣ Train Logistic Regression
# ---------------------------
model = LogisticRegression(
    max_iter=3000,
    class_weight='balanced',
    C=0.5
)

model.fit(X_train_vect, y_train)

# Accuracy
train_acc = accuracy_score(y_train, model.predict(X_train_vect))
test_acc = accuracy_score(y_test, model.predict(X_test_vect))

print(f"Training Accuracy: {train_acc:.4f}")
print(f"Testing Accuracy: {test_acc:.4f}")

# ---------------------------
# 6️⃣ Save Model & Vectorizer
# ---------------------------
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("✅ Model & Vectorizer Saved Successfully!")
