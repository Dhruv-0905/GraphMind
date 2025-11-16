# src/module3_advanced_analytics/advanced.py

import networkx as nx
import pandas as pd
from textblob import TextBlob

def recommend_friends(G: nx.Graph, user_id: int, top_n: int = 5):
    """
    Recommends new friends for a given user based on the number of common neighbors.
    This implements a "People You May Know" feature.

    Args:
        G: The NetworkX graph.
        user_id: The ID of the user to get recommendations for.
        top_n: The number of recommendations to return.

    Returns:
        A list of tuples, where each tuple contains a recommended user ID and the
        number of common neighbors.
    """
    if user_id not in G:
        return []

    recommendations = []
    neighbors_of_user = set(G.neighbors(user_id))
    
    for node in G.nodes():
        # Check if the node is not the user themselves and not already a friend
        if node != user_id and node not in neighbors_of_user:
            # Calculate common neighbors
            common_neighbors = list(nx.common_neighbors(G, user_id, node))
            if common_neighbors:
                recommendations.append((node, len(common_neighbors)))
    
    # Sort recommendations by the number of common neighbors in descending order
    recommendations.sort(key=lambda x: x[1], reverse=True)
    
    return recommendations[:top_n]

def calculate_user_sentiment(posts_df: pd.DataFrame):
    """
    Calculates the average sentiment score for each user based on their posts.

    Args:
        posts_df: A pandas DataFrame with 'userid' and 'text' columns.

    Returns:
        A dictionary mapping user IDs to their average sentiment score.
    """
    if 'text' not in posts_df.columns or 'userid' not in posts_df.columns:
        raise ValueError("DataFrame must contain 'userid' and 'text' columns.")

    # Use TextBlob to calculate sentiment polarity for each post
    posts_df.loc['sentiment'] = posts_df['text'].apply(lambda text: TextBlob(str(text)).sentiment.polarity)
    
    # Group by user and calculate the average sentiment
    user_sentiment = posts_df.groupby('userid')['sentiment'].mean().to_dict()
    
    return user_sentiment
