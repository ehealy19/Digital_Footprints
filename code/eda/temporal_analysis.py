"""
Task EDA: Temporal Analysis

This script performs temporal analysis of the subreddit data, determining which
times of day are the most popular to post for all the cities together. 

Dataset: Reddit City Subreddits
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pytz
import sys
import os

def create_spark_session(master_url="local[*]"):
    """Create a Spark session for Temporal Analysis EDA"""
    spark = (
        SparkSession.builder
        .appName("Temporal Analysis")
        .master(master_url)
        .getOrCreate()
    )
    hadoop_conf = spark._jsc.hadoopConfiguration()
    hadoop_conf.set("fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    hadoop_conf.set("fs.s3a.aws.credentials.provider",
                    "com.amazonaws.auth.InstanceProfileCredentialsProvider")
    hadoop_conf.set("fs.s3a.endpoint", "s3.amazonaws.com")

    return spark

def read_parqet(spark, folder_path):
    """Read in a Parquet file into a Spark DataFrame."""
    df = spark.read.parquet(folder_path)
    return df

def convert_to_timezone(df):
    """Converting each of the times to local time based on city location."""
    # mapping of the different timezones
    city_timezone_map = {
        "NYC": "America/New_York",
        "LosAngeles": "America/Los_Angeles",
        "chicago": "America/Chicago",
        "houston": "America/Chicago",
        "phoenix": "America/Phoenix",         
        "philadelphia": "America/New_York",
        "jacksonville": "America/New_York",
        "Charlotte": "America/New_York",
        "Columbus": "America/New_York",
        "indianapolis": "America/Indiana/Indianapolis",
        "Seattle": "America/Los_Angeles",
        "Denver": "America/Denver",
        "okc": "America/Chicago",
        "nashville": "America/Chicago",
        "LasVegas": "America/Los_Angeles",
        "boston": "America/New_York",
        "Atlanta": "America/New_York",
        "Miami": "America/New_York",
        "Portland": "America/Los_Angeles",
        "Detroit": "America/Detroit",
        "Minneapolis": "America/Chicago",
        "SaltLakeCity": "America/Denver",
        "NewOrleans": "America/Chicago"
    }
    # converting to correct local time
    def convert_timestamp(utc_ts, city):
        if utc_ts is None or city not in city_timezone_map:
            return None
        utc_dt = pd.to_datetime(utc_ts, unit='s', utc=True)
        tz = pytz.timezone(city_timezone_map[city])
        return utc_dt.astimezone(tz).hour
    convert_udf = F.udf(lambda ts, city: convert_timestamp(ts, city), IntegerType())
    df_local = df.withColumn("local_hour", convert_udf(F.col("created_utc"), F.col("subreddit")))
    return df_local

def count_submissions(df):
    """Counting the number of submissions per the hour of the day."""
    df = df.withColumn("local_date",F.from_unixtime(F.col("created_utc"), "yyyy-MM-dd"))
    df = df.withColumn("day_of_week", F.date_format(F.col("local_date"), "E"))
    daily_counts = (df.groupBy("local_date", "local_hour").agg(F.countDistinct("id").alias("num_posts")))
    avg_counts = (daily_counts.groupBy("local_hour").agg(F.avg("num_posts").alias("avg_posts_per_hour")).orderBy("local_hour"))
    weekly_counts = (df.groupBy("day_of_week").agg(F.countDistinct("id").alias("num_posts")).orderBy("num_posts", ascending=False))

    # average and weekly counts
    avg_pd = avg_counts.toPandas()
    weekly_pd = weekly_counts.toPandas()

    # getting the most active day of the week
    most_active_day = weekly_pd.iloc[0]["day_of_week"]
    least_active_day = weekly_pd.iloc[-1]["day_of_week"]
    avg_pd = avg_counts.toPandas()
    peak_hour = int(avg_pd.loc[avg_pd["avg_posts_per_hour"].idxmax(), "local_hour"])
    low_hour = int(avg_pd.loc[avg_pd["avg_posts_per_hour"].idxmin(), "local_hour"])

    # outputting day of week and hourly counts
    os.makedirs("output", exist_ok=True)
    avg_pd.to_csv("output/hourly_avg_posts.csv", index=False)
    weekly_pd.to_csv("output/weekly_post_counts.csv", index=False)
    return avg_counts

def main():
    """Main function for Lab Temporal Analysis"""
    # starting the spark session
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    spark = create_spark_session(master_url)

    # reading in the parquet files
    posts_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
    posts_df = read_parqet(spark, posts_file)

    # converting to timezone and counting the submissions
    df_local = convert_to_timezone(posts_df)
    count_df = count_submissions(df_local)

    # stopping spark
    spark.stop()

if __name__ == "__main__":
    main()