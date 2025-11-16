# src/app.py

import streamlit as st
import pandas as pd
import networkx as nx
import os

# Import all necessary functions from your custom modules
from ingestion.ingest import run_ingestion
from advanced_analytics.advanced_ml import (
    generate_node_embeddings, create_link_prediction_dataset,
    train_link_prediction_model, get_ml_recommendations,
    load_sentiment_pipeline, analyze_sentiment_for_posts
)
from visualization.static_viz import create_static_graph
from networkx.algorithms import community as nx_comm

st.set_page_config(layout="wide", page_title="SAGE v2.0 Final")
st.title("SAGE v2.0 - AI-Powered Social Network Analysis")

# --- GRANULAR & ROBUST CACHING STRATEGY ---

@st.cache_resource
def get_base_graph():
    """Loads data via Spark and returns a NetworkX graph. Runs only once per session."""
    print("--- CACHE MISS: Running Spark job and creating base graph. (One-time cost) ---")
    spark_df = run_ingestion()
    pandas_df = spark_df.toPandas()
    spark_df.sparkSession.stop()
    G = nx.from_pandas_edgelist(pandas_df, 'source', 'destination')
    print("--- Base graph created and cached. ---")
    return G

@st.cache_resource
def get_link_prediction_model(_G, walk_length, num_walks, dimensions):
    """
    Trains the Node2Vec and link prediction models.
    Re-runs only if you change a hyperparameter slider.
    """
    print(f"--- CACHE MISS: Training link prediction model with new parameters (Walks: {num_walks}, Dims: {dimensions}). ---")
    embeddings = generate_node_embeddings(_G, walk_length=walk_length, num_walks=num_walks, dimensions=dimensions)
    model = train_link_prediction_model(*create_link_prediction_dataset(_G, embeddings))
    print("--- Link prediction model and embeddings are cached. ---")
    return embeddings, model

@st.cache_resource
def get_community_data(_G):
    """Detects communities in the graph. Runs only once."""
    print("--- CACHE MISS: Detecting communities. ---")
    communities = nx_comm.louvain_communities(_G, seed=123)
    sorted_communities = sorted(communities, key=len, reverse=True)
    print("--- Communities detected and cached. ---")
    return sorted_communities

@st.cache_resource
def get_sentiment_model():
    """Loads the Hugging Face sentiment model. Runs only once."""
    print("--- CACHE MISS: Loading sentiment analysis model. ---")
    pipeline = load_sentiment_pipeline()
    print("--- Sentiment model cached. ---")
    return pipeline

# --- Sidebar for Parameter Tuning ---
st.sidebar.title("⚙️ Model Tuning")
st.sidebar.info("Changing these sliders will re-train the link prediction model with the new settings.")
top_n = st.sidebar.slider("Number of Recommendations", 5, 20, 10, 1)
dimensions = st.sidebar.select_slider("Embedding Dimensions", [32, 64, 128], 64)
num_walks = st.sidebar.select_slider("Walks per Node", [50, 100, 200], 100)
walk_length = st.sidebar.select_slider("Walk Length", [20, 30, 40], 30)

# --- Main Application ---
try:
    G = get_base_graph()
    embeddings, model = get_link_prediction_model(G, walk_length, num_walks, dimensions)
    communities = get_community_data(G)
    
    st.success("Core AI models and graph data are loaded from cache!")

    # UI Sections
    st.header("🔗 ML Link Prediction & Visualization")
    user_id = st.number_input("Enter a User ID:", value=107, min_value=min(G.nodes()), max_value=max(G.nodes()))
    
    col1, col2 = st.columns([1, 2])
    with col1:
        if st.button("Get Recommendations"):
            recs = get_ml_recommendations(G, embeddings, model, user_id, top_n=top_n)
            st.dataframe(pd.DataFrame(recs, columns=["Recommended User", "Link Probability"]))
    with col2:
        if st.button("Generate Static Graph"):
            image_path = create_static_graph(G, user_id=user_id)
            if image_path: st.image(image_path)
            else: st.error("User not found.")

    st.divider()

    with st.expander("🤝 Show Top Communities"):
        st.write(f"The network has **{len(communities)}** communities. Here are the top 10 by size:")
        community_summary = pd.DataFrame([len(c) for c in communities[:10]], columns=["Number of Members"])
        community_summary.index += 1
        st.table(community_summary)

    # --- Sentiment Analysis Section with Validation ---
    with st.expander("💬 Run Advanced Sentiment Analysis"):
        st.info("Analyzes posts from `data/sentiment_posts.csv` for the top 10 most influential users.")
        if st.button("Analyze Influencer Sentiment"):
            try:
                posts_df = pd.read_csv("data/sentiment_posts.csv", encoding='latin-1', header=None, names=['target', 'ids', 'date', 'flag', 'userid', 'text'])
                posts_df['userid'] = posts_df['userid'].astype(str) # Ensure userid is a string for matching

                pagerank = nx.pagerank(G, alpha=0.85)
                top_10_users = [user for user, score in sorted(pagerank.items(), key=lambda item: item[1], reverse=True)[:10]]
                top_10_user_ids_str = [str(u) for u in top_10_users]
                
                # --- THIS IS THE FIX ---
                # Filter posts and check if any were found
                posts_from_influencers = posts_df[posts_df['userid'].isin(top_10_user_ids_str)].copy()
                st.write(f"Found **{len(posts_from_influencers)}** posts from the top 10 influencers.")

                if not posts_from_influencers.empty:
                    with st.spinner("Analyzing sentiments..."):
                        sentiment_pipeline = get_sentiment_model()
                        user_sentiments = analyze_sentiment_for_posts(posts_from_influencers, sentiment_pipeline)
                        
                        results_list = []
                        for user_id_int in top_10_users:
                            # Use .get() with a default of 0.0 to handle users with no posts
                            avg_sentiment = user_sentiments.get(str(user_id_int), 0.0) 
                            results_list.append({"User ID": user_id_int, "Avg. Sentiment": avg_sentiment})
                        
                        st.table(pd.DataFrame(results_list))
                else:
                    st.warning("Could not find any posts for the top 10 influential users in the provided CSV file.")
                # --- END OF FIX ---
                    
            except FileNotFoundError:
                st.error("`sentiment_posts.csv` not found in the `data` folder.")

except Exception as e:
    st.error(f"An unexpected error occurred: {e}")
