# src/module1_ingestion/ingest.py

import os
import pathlib
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, least, greatest
from pyspark.sql.types import StructType, StructField, IntegerType

def run_ingestion():
    """
    Initializes a Spark session WITH GRAPHRAMES, loads and cleans data,
    and returns a clean Spark DataFrame of edges.
    """
    spark = None
    try:
        graphframes_package = "graphframes:graphframes:0.8.3-spark3.5-s_2.12"
        
        spark = (SparkSession.builder
                 .appName("SAGE_v2_Ingestion")
                 .master("local[*]")
                 .config("spark.jars.packages", graphframes_package)
                 .getOrCreate())

        print("Spark session with GraphFrames initialized successfully.")
        
        # ... the rest of the file remains the same, but we will now return a Spark DataFrame
        
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
        data_path_str = os.path.join(project_root, "data", "facebook_combined.txt")
        data_path_uri = pathlib.Path(data_path_str).as_uri()

        schema = StructType([
            StructField("user_a", IntegerType(), True),
            StructField("user_b", IntegerType(), True)
        ])

        raw_df = spark.read.csv(data_path_uri, schema=schema, sep=" ")
        
        cleaned_df = raw_df.na.drop().filter(col("user_a") != col("user_b"))
        
        cleaned_df = (cleaned_df
                      .withColumn("source", least(col("user_a"), col("user_b")))
                      .withColumn("destination", greatest(col("user_a"), col("user_b"))))
        
        cleaned_df = cleaned_df.select("source", "destination").distinct()
        
        # We no longer convert to Pandas here. We return the distributed Spark DataFrame.
        return cleaned_df

    except Exception as e:
        print(f"An error occurred: {e}")
        if spark:
            spark.stop()
        return None

# Note: We remove the __main__ block as this module will be called by the app.
