# src/module2_core_analytics/distributed_analytics.py

from pyspark.sql import DataFrame
from pyspark.sql.functions import col, desc
from graphframes import GraphFrame

def run_distributed_analytics(edges_df: DataFrame):
    """
    Takes a clean Spark DataFrame of edges, builds a GraphFrame,
    and performs distributed graph analyses.

    Returns:
        A dictionary containing analysis results as Pandas DataFrames.
    """
    print("\n--- Starting Module 1 (v2.0): Distributed Analytics ---")

    # --- THE FIX: Rename columns to meet GraphFrame requirements ---
    # GraphFrames requires specific column names: 'src' for source and 'dst' for destination.
    edges_renamed_df = edges_df.withColumnRenamed("source", "src").withColumnRenamed("destination", "dst")
    # --- END OF FIX ---

    # 1. Create a vertices DataFrame from the *renamed* edge DataFrame
    # This ensures consistency.
    vertices_df = (edges_renamed_df.select(col("src").alias("id"))
                   .union(edges_renamed_df.select(col("dst").alias("id")))
                   .distinct())
    
    # 2. Create the GraphFrame using the correctly named DataFrames
    g = GraphFrame(vertices_df, edges_renamed_df)
    g.cache() # Cache for better performance on iterative algorithms
    
    print(f"GraphFrame created with {g.vertices.count()} vertices and {g.edges.count()} edges.")

    # 3. Distributed Influence Analysis
    print("Calculating PageRank in a distributed manner...")
    pagerank_results = g.pageRank(resetProbability=0.15, maxIter=10)
    top_5_pagerank = (pagerank_results.vertices
                      .orderBy(desc("pagerank"))
                      .limit(5)
                      .toPandas())

    print("Calculating Degree Centrality in a distributed manner...")
    degrees = g.degrees
    top_5_degree = (degrees
                    .orderBy(desc("degree"))
                    .limit(5)
                    .toPandas())

    # 4. Distributed Community Detection
    print("Detecting communities with Label Propagation...")
    communities = g.labelPropagation(maxIter=5)
    community_summary = (communities
                         .groupBy("label")
                         .count()
                         .orderBy(desc("count"))
                         .limit(10)
                         .toPandas())

    # 5. Compile and Return Results
    results = {
        "graph_summary": {
            "total_nodes": g.vertices.count(),
            "total_edges": g.edges.count()
        },
        "influence_analysis": {
            "top_5_by_pagerank": top_5_pagerank,
            "top_5_by_degree": top_5_degree
        },
        "community_detection": {
            "summary": community_summary
        }
    }
    
    print("--- Distributed Analytics Finished ---")
    return results
