import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Sample Unstructured Text Data (Can be expanded to other types like Images, Audio, etc.)
documents = [
    "Apple releases new iPhone with better camera",
    "Samsung unveils new Galaxy smartphone with AI features",
    "Tesla launches new self-driving car update",
    "Ford introduces an electric vehicle with advanced battery",
    "Bitcoin hits a new all-time high price",
    "Ethereum gains popularity among investors"
]

# Step 1: Convert Unstructured Data into Features using TF-IDF
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(documents)

# Step 2: Unsupervised Learning (Clustering) to Assign Initial Labels
kmeans = KMeans(n_clusters=2, random_state=42)  # Assuming two categories: Tech and Finance
pseudo_labels = kmeans.fit_predict(X)  # Unsupervised clustering assigns categories

# Step 3: Convert Data to Structured Format
df = pd.DataFrame({"Text": documents, "Cluster_Label": pseudo_labels})
print("\nStructured Data with Initial Labels:\n", df)

# Step 4: Supervised Learning - Train a Classifier on Pseudo-Labels
X_train, X_test, y_train, y_test = train_test_split(X, pseudo_labels, test_size=0.3, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Step 5: Evaluate Model Performance
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Step 6: Predict on New Data
new_documents = ["Tesla improves battery technology", "Bitcoin experiences a market crash"]
X_new = vectorizer.transform(new_documents)
new_predictions = model.predict(X_new)

for doc, label in zip(new_documents, new_predictions):
    print(f"Document: {doc} -> Predicted Category: {label}")
