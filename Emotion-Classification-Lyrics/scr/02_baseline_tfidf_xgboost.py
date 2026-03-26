import pandas as pd
import json
from sklearn.model_selection import RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from xgboost import XGBClassifier

print("🚀 Initializing data loading and Ekman dimensionality reduction pipeline...")

# ===============================
# 1. Load Mapping Dictionaries (Numeric ID -> Emotion -> Ekman Category)
# ===============================
# Load emotion names
with open("emotions.txt", "r") as f:
    emotion_names = f.read().splitlines()

# Load Ekman mapping JSON
with open("ekman_mapping.json", "r") as f:
    ekman_mapping = json.load(f)

# Construct reverse mapping dictionary: Numeric ID -> Ekman Category
id_to_ekman = {}
for idx, name in enumerate(emotion_names):
    assigned = False
    for ekman_label, specific_emotions in ekman_mapping.items():
        if name in specific_emotions:
            id_to_ekman[str(idx)] = ekman_label
            assigned = True
            break
    if not assigned:
        id_to_ekman[str(idx)] = 'neutral' # Fallback strategy

# ===============================
# 2. Load and Preprocess Datasets
# ===============================
# Note: GoEmotions TSV files do not contain headers
train = pd.read_csv("train.tsv", sep="\t", header=None, names=["text", "labels", "id"])
dev = pd.read_csv("dev.tsv", sep="\t", header=None, names=["text", "labels", "id"])

# Drop instances with missing text to prevent TF-IDF failure
train = train.dropna(subset=["text"])
dev = dev.dropna(subset=["text"])

# Extract primary label ID and map to Ekman macro-dimensions
train["ekman_label"] = train["labels"].astype(str).str.split(",").str[0].map(id_to_ekman)
dev["ekman_label"] = dev["labels"].astype(str).str.split(",").str[0].map(id_to_ekman)

print(f"📊 Ekman label distribution in training set:\n{train['ekman_label'].value_counts()}")

# ===============================
# 3. Label Encoding for XGBoost
# ===============================
le = LabelEncoder()
y_train = le.fit_transform(train["ekman_label"])
y_dev = le.transform(dev["ekman_label"])

X_train = train["text"]
X_dev = dev["text"]

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))
sample_weights = np.array([class_weights[i] for i in y_train])

# ===============================
# 4. Construct ML Pipeline
# ===============================
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("clf", XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        use_label_encoder=False
    ))
])

# ===============================
# 5. Define Hyperparameter Search Space
# ===============================
param_dist = {
    "tfidf__ngram_range": [(1,1), (1,2)],
    "tfidf__max_features": [5000, 10000], 
    "tfidf__min_df": [2,5],
    "clf__n_estimators": [100, 200],      
    "clf__max_depth": [3,5],
    "clf__learning_rate": [0.05, 0.1]
}

# ===============================
# 6. Execute RandomizedSearchCV
# ===============================
search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_dist,
    n_iter=15,    
    scoring="f1_macro",
    cv=3,         
    n_jobs=-1,
    verbose=3     # Set to 3 to display detailed CV progress
)

print("\n🔥 Commencing hyperparameter grid search (Please monitor progress below)...")
search.fit(X_train, y_train, clf__sample_weight=sample_weights)

print("\n✅ Optimal hyperparameters identified:")
print(search.best_params_)

# ===============================
# 7. Model Evaluation on Validation Set
# ===============================
pred = search.best_estimator_.predict(X_dev)
print("\n📊 Final Classification Report (Ekman 7 Categories):")
print(classification_report(y_dev, pred, target_names=le.classes_))