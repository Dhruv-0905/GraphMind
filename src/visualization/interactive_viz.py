# src/module4_visualization/interactive_viz.py

import networkx as nx
from pyvis.network import Network
import os

def create_ego_graph(G: nx.Graph, user_id: int, file_name: str = "ego_graph.html"):
    """
    Generates an interactive HTML visualization of the ego graph for a specific user.
    An ego graph consists of a central node and its immediate neighbors.
    """
    print(f"Generating ego graph for user {user_id}...")

    if user_id not in G:
        print(f"User {user_id} not found in graph.")
        return None

    # Create the subgraph containing only the user and their direct friends
    nodes_to_show = list(G.neighbors(user_id)) + [user_id]
    subgraph = G.subgraph(nodes_to_show)

    net = Network(height="600px", width="100%", bgcolor="#222222", font_color="white", notebook=True, cdn_resources='in_line')
    net.from_nx(subgraph)

    # Make the central node larger and a different color
    for node in net.nodes:
        if node["id"] == user_id:
            node["color"] = "#ff4b4b"
            node["size"] = 50

    net.repulsion(node_distance=200, central_gravity=0.1, spring_length=150)
    
    output_dir = "generated"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    file_path = os.path.join(output_dir, file_name)
    
    # Save with explicit UTF-8 encoding
    html_content = net.generate_html()
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Ego graph saved to {file_path}")
    return file_path
