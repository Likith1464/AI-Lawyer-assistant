import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# CSV files with legal data
csv_files = ["Index.csv", "Constitution Of India.csv"]

# Load and merge data
documents = []
metadata = []
for file in csv_files:
    if os.path.exists(file):
        df = pd.read_csv(file, encoding="latin1")
        for i, row in df.iterrows():
            text_parts = [str(v) for v in row if pd.notna(v)]
            text = " ".join(text_parts)
            documents.append(text)
            metadata.append({"file": file, "row": i})
    else:
        print(f"⚠ File not found: {file}")

# Create output folder
os.makedirs("indian_law_index", exist_ok=True)

# Create TF-IDF model
vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(documents)

# Save artifacts
joblib.dump(vectorizer, "indian_law_index/tfidf_vectorizer.joblib")
save_npz("indian_law_index/tfidf_matrix.npz", tfidf_matrix)
pd.DataFrame(metadata).to_csv("indian_law_index/metadata.csv", index=False)

print("✅ Index built successfully! Files saved in 'indian_law_index'")
