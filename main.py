import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# -----------------------
# Load Dataset
# -----------------------
data = pd.read_csv("spam.csv", encoding='latin-1')

data = data[['v1', 'v2']]
data.columns = ['label', 'message']
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# -----------------------
# Vectorization
# -----------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['message'])
y = data['label']

# -----------------------
# Train Test Split
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------
# Train Model
# -----------------------
model = LogisticRegression(class_weight='balanced', max_iter=1000)
model.fit(X_train, y_train)

# -----------------------
# Evaluate
# -----------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

joblib.dump(cm, "confusion_matrix.pkl")

# -----------------------
# Save Everything
# -----------------------
joblib.dump(model, "scam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(accuracy, "accuracy.pkl")

print("Model saved successfully!")
print(f"Accuracy: {accuracy*100:.2f}%")


