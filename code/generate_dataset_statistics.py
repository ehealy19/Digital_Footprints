#!/usr/bin/env python3
import logging
import os
import sys
from datetime import datetime
from typing import (
    List,
    Optional,
)

from pyspark.sql import (
    DataFrame,
    SparkSession,
)
from pyspark.sql.functions import (
    avg,
    coalesce,
    col,
    count,
    date_format,
    from_unixtime,
    lit,
    max as spark_max,
    min as spark_min,
    sum as spark_sum,
    to_date,
    year,
    month,
    concat_ws,
    when,
)

logging.basicConfig(level=logging.INFO,format="%(asctime)s - %(levelname)s - %(message)s",)

logger = logging.getLogger(__name__)


def _create_spark_session(master_url: Optional[str] = None,) -> SparkSession:
    spark_builder = (
        SparkSession.builder
        .appName("Reddit_Dataset_Statistics")
        .config("spark.executor.memory", "4g")
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
    )

    # Configure S3 access if on cluster
    if master_url:
        spark_builder = (
            spark_builder
            .master(master_url)
            .config("spark.executor.cores", "2")
            .config("spark.cores.max", "6")
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
            .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                    "com.amazonaws.auth.InstanceProfileCredentialsProvider")
        )
    else:
        # Local mode - use local filesystem or S3 with credentials
        spark_builder = spark_builder.master("local[*]")

    spark = spark_builder.getOrCreate()
    logger.info("Spark session created successfully")
    return spark


def _read_filtered_data(
    spark: SparkSession,
    data_type: str,
    net_id: str,
) -> DataFrame:
    s3_path = f"s3a://{net_id}-dsan6000-datasets/project/reddit/parquet/{data_type}/"

    logger.info(f"Reading filtered {data_type} data from: {s3_path}")
    print(f"Reading filtered {data_type} data from S3...")

    df = spark.read.parquet(s3_path)

    df = df.withColumn(
        "date",
        to_date(from_unixtime(col("created_utc")))
    )

    df = df.withColumn(
        "year_month",
        date_format(col("date"), "yyyy-MM")
    )

    row_count = df.count()
    logger.info(f"Loaded {row_count:,} rows of {data_type} data")
    print(f"Loaded {row_count:,} rows of {data_type} data")

    return df


def _get_data_size_gb(
    spark: SparkSession,
    s3_path: str,
) -> float:
    try:
        logger.info("Calculating data size (using row count estimate)...")
        return 0.0
    except Exception as e:
        logger.warning(f"Could not calculate exact size: {e}")
        return 0.0


def _generate_dataset_summary(
    spark: SparkSession,
    comments_df: DataFrame,
    submissions_df: DataFrame,
    net_id: str,
    output_dir: str,
) -> None:
    logger.info("Generating dataset_summary.csv...")
    print("\nGenerating dataset_summary.csv...")

    summary_rows = []

    for data_type, df in [("comments", comments_df), ("submissions", submissions_df)]:
        total_rows = df.count()
        
        date_stats = df.agg(
            spark_min(col("date")).alias("min_date"),
            spark_max(col("date")).alias("max_date")
        ).collect()[0]
        
        date_range_start = date_stats["min_date"]
        date_range_end = date_stats["max_date"]

        size_gb = (total_rows * 500) / (1024 ** 3)

        summary_rows.append({
            "data_type": data_type,
            "total_rows": total_rows,
            "size_gb": round(size_gb, 2),
            "date_range_start": str(date_range_start) if date_range_start else "",
            "date_range_end": str(date_range_end) if date_range_end else "",
        })

        print(f"  {data_type}: {total_rows:,} rows, ~{size_gb:.2f} GB")

    summary_df = spark.createDataFrame(summary_rows)
    output_path = os.path.join(output_dir, "dataset_summary.csv")
    
    import pandas as pd
    summary_pd = summary_df.toPandas()
    summary_pd.to_csv(output_path, index=False)

    logger.info(f"Saved dataset_summary.csv to {output_path}")
    print(f"✓ Saved dataset_summary.csv")


def _generate_subreddit_statistics(
    spark: SparkSession,
    comments_df: DataFrame,
    submissions_df: DataFrame,
    output_dir: str,
) -> None:
    logger.info("Generating subreddit_statistics.csv...")
    print("\nGenerating subreddit_statistics.csv...")

    comments_stats = comments_df.groupBy("subreddit").agg(
        count("*").alias("num_comments"),
        avg("score").alias("avg_score"),
        spark_min(col("date")).alias("min_date"),
        spark_max(col("date")).alias("max_date")
    ).withColumnRenamed("subreddit", "subreddit_comments")

    submissions_stats = submissions_df.groupBy("subreddit").agg(
        count("*").alias("num_submissions"),
        avg("score").alias("avg_score_submissions"),
        spark_min(col("date")).alias("min_date_submissions"),
        spark_max(col("date")).alias("max_date_submissions")
    ).withColumnRenamed("subreddit", "subreddit_submissions")

    subreddit_stats = comments_stats.join(
        submissions_stats,
        comments_stats.subreddit_comments == submissions_stats.subreddit_submissions,
        "full_outer"
    ).select(
        coalesce(col("subreddit_comments"), col("subreddit_submissions")).alias("subreddit"),
        col("num_comments").alias("num_comments"),
        col("num_submissions").alias("num_submissions"),
        (col("num_comments") + col("num_submissions")).alias("total_rows"),
        coalesce(col("avg_score"), col("avg_score_submissions")).alias("avg_score"),
        concat_ws(
            " to ",
            coalesce(col("min_date"), col("min_date_submissions")),
            coalesce(col("max_date"), col("max_date_submissions"))
        ).alias("date_range")
    ).orderBy("subreddit")

    subreddit_stats = subreddit_stats.withColumn(
        "num_comments",
        when(col("num_comments").isNull(), 0).otherwise(col("num_comments"))
    ).withColumn(
        "num_submissions",
        when(col("num_submissions").isNull(), 0).otherwise(col("num_submissions"))
    ).withColumn(
        "total_rows",
        col("num_comments") + col("num_submissions")
    )

    output_path = os.path.join(output_dir, "subreddit_statistics.csv")
    
    import pandas as pd
    subreddit_pd = subreddit_stats.toPandas()
    subreddit_pd.to_csv(output_path, index=False)

    logger.info(f"Saved subreddit_statistics.csv to {output_path}")
    print(f"✓ Saved subreddit_statistics.csv")
    print(f"  Found {subreddit_stats.count()} unique subreddits")


def _generate_temporal_distribution(
    spark: SparkSession,
    comments_df: DataFrame,
    submissions_df: DataFrame,
    output_dir: str,
) -> None:
    logger.info("Generating temporal_distribution.csv...")
    print("\nGenerating temporal_distribution.csv...")

    comments_temporal = comments_df.groupBy("year_month").agg(
        count("*").alias("num_comments")
    ).withColumn("num_submissions", lit(0))

    submissions_temporal = submissions_df.groupBy("year_month").agg(
        count("*").alias("num_submissions")
    ).withColumn("num_comments", lit(0))

    temporal_df = comments_temporal.unionByName(submissions_temporal).groupBy("year_month").agg(
        spark_sum("num_comments").alias("num_comments"),
        spark_sum("num_submissions").alias("num_submissions")
    ).withColumn(
        "total_rows",
        col("num_comments") + col("num_submissions")
    ).orderBy("year_month")

    output_path = os.path.join(output_dir, "temporal_distribution.csv")
    
    import pandas as pd
    temporal_pd = temporal_df.toPandas()
    temporal_pd.to_csv(output_path, index=False)

    logger.info(f"Saved temporal_distribution.csv to {output_path}")
    print(f"✓ Saved temporal_distribution.csv")
    print(f"  Found {temporal_df.count()} time periods")


def main() -> int:
    logger.info("Starting dataset statistics generation")
    print("=" * 80)
    print("REDDIT DATASET STATISTICS GENERATOR")
    print("=" * 80)

    if len(sys.argv) < 2:
        print("Error: NET_ID not provided")
        print("Usage: python generate_dataset_statistics.py <NET_ID> [master_url] [output_dir]")
        return 1

    net_id = sys.argv[1]
    logger.info(f"Using NET_ID: {net_id}")
    print(f"\nNET_ID: {net_id}")

    master_url = None
    if len(sys.argv) > 2:
        master_url = sys.argv[2]
        print(f"Spark Master: {master_url}")

    output_dir = "data/csv"
    if len(sys.argv) > 3:
        output_dir = sys.argv[3]

    os.makedirs(output_dir, exist_ok=True)

    print(f"Output directory: {output_dir}")

    spark = _create_spark_session(master_url)

    try:
        print("\n" + "=" * 80)
        print("Reading filtered data...")
        print("=" * 80)

        comments_df = _read_filtered_data(spark, "comments", net_id)
        submissions_df = _read_filtered_data(spark, "submissions", net_id)

        print("\n" + "=" * 80)
        print("Generating statistics...")
        print("=" * 80)

        _generate_dataset_summary(spark, comments_df, submissions_df, net_id, output_dir)
        _generate_subreddit_statistics(spark, comments_df, submissions_df, output_dir)
        _generate_temporal_distribution(spark, comments_df, submissions_df, output_dir)

        total_comments = comments_df.count()
        total_submissions = submissions_df.count()
        total_rows = total_comments + total_submissions

        print("\n" + "=" * 80)
        print("STATISTICS GENERATION COMPLETED!")
        print("=" * 80)
        print(f"\nTotal Comments: {total_comments:,}")
        print(f"Total Submissions: {total_submissions:,}")
        print(f"Total Rows: {total_rows:,}")
        
        if total_rows >= 10_000_000:
            print(f"\n Dataset meets requirement: {total_rows:,} >= 10,000,000 rows")
        else:
            print(f"\n Dataset below requirement: {total_rows:,} < 10,000,000 rows")

        print(f"\nOutput files saved to:")
        print(f"  - {output_dir}/dataset_summary.csv")
        print(f"  - {output_dir}/subreddit_statistics.csv")
        print(f"  - {output_dir}/temporal_distribution.csv")
        print("=" * 80)

        success = True

    except Exception as e:
        logger.exception(f"Error during statistics generation: {str(e)}")
        print(f"\n Error: {str(e)}")
        import traceback
        traceback.print_exc()
        success = False

    finally:
        spark.stop()
        logger.info("Spark session stopped")

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

