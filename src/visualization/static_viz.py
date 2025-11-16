# src/module4_visualization/static_viz.py

import networkx as nx
import matplotlib.pyplot as plt
import os

def create_static_graph(G: nx.Graph, user_id: int, file_name: str = "static_ego_graph.png"):
    if user_id not in G:
        return None

    print(f"Generating static graph for user {user_id}...")
    
    nodes_to_show = list(G.neighbors(user_id)) + [user_id]
    subgraph = G.subgraph(nodes_to_show)

    plt.figure(figsize=(12, 12))
    pos = nx.spring_layout(subgraph, seed=42)
    
    node_colors = ['#ff4b4b' if n == user_id else '#1f78b4' for n in subgraph.nodes()]
    node_sizes = [1500 if n == user_id else 500 for n in subgraph.nodes()]

    nx.draw_networkx_nodes(subgraph, pos, node_size=node_sizes, node_color=node_colors)
    nx.draw_networkx_edges(subgraph, pos, width=1.0, alpha=0.7, edge_color='gray')
    nx.draw_networkx_labels(subgraph, pos, font_size=10, font_color='white')

    plt.title(f"Static Network for User {user_id}", size=15)
    plt.axis('off')

    output_dir = "generated"
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, file_name)
    
    plt.savefig(file_path, format="PNG", bbox_inches="tight", dpi=150)
    plt.close()

    print(f"Static graph image saved to {file_path}")
    return file_path
