# src/module2_core_analytics/analytics.py

import networkx as nx
import pandas as pd
from networkx.algorithms import community as nx_comm

def run_core_analytics(pandas_df: pd.DataFrame):
    print("\n--- Starting Module 2: Core Analytics (with Pandas DataFrame) ---")

    # 1. Convert Pandas DataFrame to NetworkX Graph
    print("Converting Pandas DataFrame to NetworkX graph...")
    G = nx.from_pandas_edgelist(pandas_df, 'source', 'destination')
    
    # ... the rest of the function is exactly the same ...
    
    print(f"Graph created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    print("Calculating centrality measures...")
    degree_centrality = nx.degree_centrality(G)
    pagerank = nx.pagerank(G, alpha=0.85)
    betweenness_centrality = nx.betweenness_centrality(G, k=100, normalized=True)
    top_5_degree = sorted(degree_centrality.items(), key=lambda item: item[1], reverse=True)[:5]
    top_5_pagerank = sorted(pagerank.items(), key=lambda item: item[1], reverse=True)[:5]
    top_5_betweenness = sorted(betweenness_centrality.items(), key=lambda item: item[1], reverse=True)[:5]

    print("Detecting communities using Louvain method...")
    communities = nx_comm.louvain_communities(G, seed=123)
    
    print("Compiling results...")
    results = {
        "graph_summary": {"total_nodes": G.number_of_nodes(), "total_edges": G.number_of_edges()},
        "influence_analysis": {
            "top_5_by_degree": top_5_degree,
            "top_5_by_pagerank": top_5_pagerank,
            "top_5_by_betweenness": top_5_betweenness
        },
        "community_detection": {"total_communities_found": len(communities), "sample_communities": [list(c) for c in communities[:3]]}
    }
    
    print("--- Core Analytics Finished ---")
    return results, G
