# src/advanced_app.py

import streamlit as st
import pandas as pd
import networkx as nx
import os

from ingestion.ingest import run_ingestion
from advanced_analytics.advanced_ml import (
    generate_node_embeddings,
    create_link_prediction_dataset,
    train_link_prediction_model,
    get_ml_recommendations,
    load_sentiment_pipeline,
    analyze_sentiment_for_posts
)

st.set_page_config(layout="wide")
st.title("SAGE v2.0 - Advanced AI/ML Module")

# --- Cached Setup Functions ---

@st.cache_resource
def setup_link_prediction_pipeline():
    """Cached function to run the data loading and link prediction model training."""
    with st.spinner("Step 1/4: Loading and cleaning data with Spark..."):
        spark_df = run_ingestion()
        pandas_df = spark_df.toPandas()
        spark_df.sparkSession.stop()
        
    with st.spinner("Step 2/4: Building graph and generating node embeddings (This will take several minutes)..."):
        G = nx.from_pandas_edgelist(pandas_df, 'source', 'destination')
        embeddings = generate_node_embeddings(G)
        
    with st.spinner("Step 3/4: Creating training data and training the link prediction model..."):
        features, labels = create_link_prediction_dataset(G, embeddings)
        model = train_link_prediction_model(features, labels)

    st.success("ML Pipeline for Link Prediction is ready!")
    return G, embeddings, model

@st.cache_resource
def get_sentiment_pipeline():
    """Cached function to load the sentiment analysis model."""
    return load_sentiment_pipeline()

# --- Main App Logic ---
try:
    G, embeddings, model = setup_link_prediction_pipeline()

    # --- Section 1: Link Prediction ---
    st.header("🔗 ML-Powered Link Prediction")
    user_id_input = st.number_input(
        "Enter a User ID to get friend recommendations for:", 
        min_value=0, max_value=max(G.nodes()), value=107, step=1
    )

    if st.button("Get Link Recommendations"):
        with st.spinner(f"Generating recommendations for user {user_id_input}..."):
            recommendations = get_ml_recommendations(G, embeddings, model, user_id=user_id_input)
            rec_df = pd.DataFrame(recommendations, columns=["Recommended User ID", "Link Probability"])
            rec_df["Link Probability"] = rec_df["Link Probability"].map('{:.2%}'.format)
            st.subheader(f"Top 10 Recommendations for User {user_id_input}:")
            st.table(rec_df)

    st.divider()

    # --- Section 2: Sentiment Analysis ---
    st.header("💬 Advanced Sentiment Analysis")
    if st.checkbox("Run Sentiment Analysis on Top Influencers"):
        try:
            project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            posts_path = os.path.join(project_root, "data", "sentiment_posts.csv")
            posts_df = pd.read_csv(posts_path, encoding='latin-1', header=None, names=['target', 'ids', 'date', 'flag', 'userid', 'text'])

            with st.spinner("Analyzing sentiment of top influencers' posts..."):
                pagerank = nx.pagerank(G, alpha=0.85)
                top_10_users = [user for user, score in sorted(pagerank.items(), key=lambda item: item[1], reverse=True)[:10]]
                
                # Filter posts to only those from our top influencers for efficiency
                posts_from_influencers = posts_df[posts_df['userid'].isin([str(u) for u in top_10_users])].copy()

                if not posts_from_influencers.empty:
                    sentiment_pipeline = get_sentiment_pipeline()
                    user_sentiments = analyze_sentiment_for_posts(posts_from_influencers, sentiment_pipeline)
                    
                    sentiment_results = []
                    for user_id in top_10_users:
                        sentiment_results.append({
                            "User ID": user_id,
                            "Avg. Sentiment": user_sentiments.get(int(user_id), "N/A")
                        })
                    st.write("Average sentiment score for the 10 most influential users (by PageRank):")
                    st.table(pd.DataFrame(sentiment_results))
                else:
                    st.warning("No posts found for the top 10 influential users in `sentiment_posts.csv`.")
        except FileNotFoundError:
            st.error("`sentiment_posts.csv` not found in the `data` folder. Cannot run sentiment analysis.")

except Exception as e:
    st.error(f"An error occurred during the pipeline setup: {e}")

