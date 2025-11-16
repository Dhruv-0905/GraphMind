# src/module3_advanced_analytics/advanced_ml.py

import networkx as nx
import numpy as np
import random
import pandas as pd
from node2vec import Node2Vec
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from transformers import pipeline
import torch

# --- Link Prediction Functions (from previous step, no changes) ---

def generate_node_embeddings(G: nx.Graph, dimensions: int = 64, walk_length: int = 30, num_walks: int = 200):
    print("--- Starting Node2Vec Embedding Generation ---")
    node2vec = Node2Vec(G, dimensions=dimensions, walk_length=walk_length, num_walks=num_walks, workers=4, quiet=True)
    print("Training Node2Vec model... This is computationally intensive.")
    model = node2vec.fit(window=10, min_count=1, batch_words=4)
    print("Node2Vec model trained successfully.")
    return model.wv

def create_link_prediction_dataset(G: nx.Graph, embeddings):
    print("Creating dataset for link prediction...")
    positive_samples = list(G.edges())
    negative_samples = []
    all_nodes = list(G.nodes())
    while len(negative_samples) < len(positive_samples):
        u, v = random.sample(all_nodes, 2)
        if not G.has_edge(u, v):
            negative_samples.append((u, v))
            
    samples = positive_samples + negative_samples
    labels = [1] * len(positive_samples) + [0] * len(negative_samples)
    features = [(embeddings[str(u)] * embeddings[str(v)]) for u, v in samples]
    return np.array(features), np.array(labels)

def train_link_prediction_model(features, labels):
    print("Training link prediction model...")
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.3, random_state=42)
    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict_proba(X_test)[:, 1]
    auc_score = roc_auc_score(y_test, predictions)
    print(f"Link prediction model trained. Test Set AUC Score: {auc_score:.4f}")
    return model

def get_ml_recommendations(G: nx.Graph, embeddings, model, user_id: int, top_n: int = 10):
    all_nodes = list(G.nodes())
    potential_friends = [node for node in all_nodes if not G.has_edge(user_id, node) and node != user_id]
    recommendation_features = [(embeddings[str(user_id)] * embeddings[str(friend)]) for friend in potential_friends]
    probabilities = model.predict_proba(recommendation_features)[:, 1]
    recommendations = sorted(zip(potential_friends, probabilities), key=lambda x: x[1], reverse=True)
    return recommendations[:top_n]


# --- NEW: Advanced Sentiment Analysis Functions ---

def load_sentiment_pipeline():
    """
    Loads the sentiment pipeline and automatically places it on the best available device:
    1. AMD GPU (via DirectML)
    2. NVIDIA GPU (via CUDA)
    3. CPU (as a fallback)
    """
    # --- THIS IS THE FIX ---
    
    device_id = -1 # Default to CPU
    device_name = "CPU"
    
    # Try to detect and use AMD GPU via DirectML
    try:
        import torch_directml
        if torch_directml.is_available():
            device_id = 0
            device_name = f"DirectML ({torch_directml.device_name(0)})"
    except ImportError:
        # If DirectML is not installed, check for NVIDIA GPU via CUDA
        pass

    # If no AMD GPU was found, check for NVIDIA GPU
    if device_id == -1:
        if torch.cuda.is_available():
            device_id = 0
            device_name = f"CUDA ({torch.cuda.get_device_name(0)})"

    print(f"✅ Sentiment model will run on: {device_name}")
        
    # Pass the determined device ID to the pipeline
    sentiment_analyzer = pipeline(
        "sentiment-analysis", 
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=device_id
    )
    # --- END OF FIX ---
    
    print("Sentiment analysis model loaded successfully.")
    return sentiment_analyzer



def analyze_sentiment_for_posts(posts_df: pd.DataFrame, sentiment_pipeline):
    """
    Analyzes the sentiment of a DataFrame of posts using a Hugging Face pipeline.
    """
    if posts_df.empty:
        return {}
        
    # The pipeline can process a list of texts in a highly optimized batch
    # We truncate text to the model's max input size to avoid errors
    texts = posts_df['text'].str.slice(0, 512).tolist()
    sentiments = sentiment_pipeline(texts)
    
    # Convert the {'label': 'POSITIVE', 'score': 0.99} output to a single numerical score
    def get_numerical_score(result):
        if result['label'] == 'POSITIVE':
            return result['score']
        else: # Assumes the other label is 'NEGATIVE'
            return -result['score']
            
    posts_df['sentiment_score'] = [get_numerical_score(s) for s in sentiments]
    
    # Group by user and calculate the average sentiment
    user_sentiment = posts_df.groupby('userid')['sentiment_score'].mean().to_dict()
    
    return user_sentiment
