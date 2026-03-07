import os
import pickle
import faiss
from sentence_transformers import SentenceTransformer
from data_loader import get_products

# -----------------------------
# File paths (saved in root)
# -----------------------------

INDEX_FILE = "faiss_index.bin"
METADATA_FILE = "product_metadata.pkl"

# -----------------------------
# Load embedding model
# -----------------------------

model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")


# -----------------------------
# Build FAISS index
# -----------------------------

def build_index():

    print("Building FAISS index...")

    products_df = get_products()

    product_texts = []

    for _, row in products_df.iterrows():

        text = f"""
        title: {row['title']}
        vendor: {row['vendor']}
        tags: {row['tags']}
        price: {row['price']}
        sizes: {row['sizes_available']}
        """

        product_texts.append(text)

    embeddings = model.encode(product_texts)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    # Save index
    faiss.write_index(index, INDEX_FILE)

    # Save metadata
    with open(METADATA_FILE, "wb") as f:
        pickle.dump(products_df.to_dict("records"), f)

    print("FAISS index saved successfully.")

    return index, products_df.to_dict("records")


# -----------------------------
# Load FAISS index
# -----------------------------

def load_index():

    if os.path.exists(INDEX_FILE) and os.path.exists(METADATA_FILE):

        print("Loading FAISS index from disk...")

        index = faiss.read_index(INDEX_FILE)

        with open(METADATA_FILE, "rb") as f:
            metadata = pickle.load(f)

        return index, metadata

    else:

        return build_index()


# -----------------------------
# Initialize index
# -----------------------------

index, metadata = load_index()


# -----------------------------
# Semantic search
# -----------------------------

def semantic_search(query, k=10):
    """Return top k semantically similar products."""

    query_embedding = model.encode([query])

    distances, indices = index.search(query_embedding, k)

    results = []

    for idx in indices[0]:

        if idx < len(metadata):
            results.append(metadata[idx])

    return results