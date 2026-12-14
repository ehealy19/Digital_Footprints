"""
Task EDA: Time of Day Analysis

This script performs temporal analysis of the subreddit data, determining which
times of day are the most popular to post by city. 

Dataset: Reddit City Subreddits

Take the submissions data and group by the subreddit for each individual city
Use the created_utc variable to extract the hour of the day that the post was made and group by the hour 
Convert the UTC time stamps to the correct time zones based on the location of city that the subreddit corresponds to
Count the number of unique submissions made during each hour
Create time series plot that depicts the number of posts per hour of the day for each of the individual city subreddits
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pytz
import sys
import os

def create_spark_session(master_url="local[*]"):
    """Create a Spark session for Time of Day EDA"""
    spark = (
        SparkSession.builder
        .appName("TimeOfDay")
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
    """
    Read in a Parquet file into a Spark DataFrame.
    @param spark: the spark session
    @param folder_path (str): path to reddit data
    return: dataframe of reddit data
    """
    df = spark.read.parquet(folder_path)
    return df

def group_city(df): 
    """
    Groups the data by the cities the subreddit belongs to.
    @param df: dataframe of reddit data
    return: dataframe grouping by city
    """
    grouped_df = df.groupBy("subreddit")
    return grouped_df

def add_city_tag(df, subreddit_col="subreddit"):
    """
    Adding a tag to tell which city the subreddit belongs to.
    @param df: dataframe of grouped data
    @param subreddit_col (str): the column of text data
    return: reddit dataframe with city tags
    """
    # defining the city -> subreddit mapping
    CITY_SUBREDDITS = {
    "houston": {
        "houstons", "HoustonSocials", "HoustonFood", "HoustonPlatonicR4R", "HoustonClassifieds", "Houstonianr4r", "HoustonEvents", "HoustonTexas", "Houstonphotography", "houstoncirclejerk", "HoustonHistory", "AskHouston", "HoustonBeer", "houstonjobs", "HoustonGardening", "HoustonGuns", "houstongeeks", "HoustonOutlaws", "PokemonGoHouston", "HoustonF1"
    },
    "new york": {
        "nyc", "asknyc", "NYKnicks", "NYYankees", "NYGiants", "newyorkcity", "FoodNYC", "NYStateOfMind", "nyjets", "nycrail", "NewYorkMets", "nycHistory", "newyork", "nyu", "circlejerknyc", "NewYorkIslanders", "columbia", "mets", "RunNYC", "MicromobilityNYC"
    },
    "philly": {
        "philly", "philadelphia", "philadelphiaforall", "PhillyPA", "PhillyPics", "Phillylist", "philadelphiajobs", "phillymeetsup", "SouthPhiladelphia", "phillycirclejerk", "PhiladelphiaHistory", "AskPhilly", "Phillies", "philadelphiamusic", "PhillyStreetArt", "PhiladelphiaFlyers", "philadelphiaeagles", "PhiladelphiaEats", "PhillyUnion", "phillyrunning", "Flyers", "Phillyriders", "Phillywiki2x"
    },
    "los angeles": {
        "AskLosAngeles", "LosAngeles", "lakers", "Dodgers", "LAClippers", "LosAngelesRams", "losangeleskings", "LAFC", "LAGalaxy", "LAlist","socialhiking", "angelsbaseball", "UCLA", "USC", "FoodLosAngeles","LosAngelesRealEstate", "LARentals", "MovingToLosAngeles","LosAngelesSocialClub", "CarIndependentLA"
    },
    "chicago": {
        "chicago", "CHICubs", "chicagobulls", "hawks", "chicagofood", "whitesox","ChicagoSuburbs", "chicagobeer", "chicagotrees", "chicagofire","AskChicago", "chicagomusicscene", "chicagojobs", "chicagohousing","ChicagoConcerts", "ChicagoList", "chicagoapartments", "ChicagoFishing","CarFreeChicago", "WindyCity"
    }}

    # mapping subreddit to city
    subreddit_to_city = {
        subreddit: city
        for city, subs in CITY_SUBREDDITS.items()
        for subreddit in subs
    }
    def dict_to_spark_map(d: dict):
        pairs = []
        for k, v in d.items():
            pairs.extend([F.lit(k), F.lit(v)])
        return F.create_map(*pairs)
    mapping_expr = dict_to_spark_map(subreddit_to_city)

    # adding the city column to the dataframe
    return df.withColumn(
        "city", mapping_expr.getItem(F.col(subreddit_col)))

def convert_to_timezone(df):
    """
    Converting each of the times to local time based on city location.
    @param df: dataframe of reddit data
    return: dataframe with time converted to local
    """
    # mapping of the different timezones
    city_timezone_map = {
        "new york": "America/New_York",
        "los angeles": "America/Los_Angeles",
        "chicago": "America/Chicago",
        "houston": "America/Chicago",   
        "philly": "America/New_York"
    }
    # converting the time based on the timezone
    def convert_timestamp(utc_ts, city):
        if utc_ts is None or city not in city_timezone_map:
            return None
        utc_dt = pd.to_datetime(utc_ts, unit='s', utc=True)
        tz = pytz.timezone(city_timezone_map[city])
        return utc_dt.astimezone(tz).hour

    # converting all times to local, so they can be compared
    convert_udf = F.udf(lambda ts, city: convert_timestamp(ts, city), IntegerType())
    df_local = df.withColumn("local_hour", convert_udf(F.col("created_utc"), F.col("city")))
    return df_local

def count_submissions(df):
    """
    Counting the number of submissions per the hour of the day.
    @param df: dataframe of reddit data with city tag
    return: dataframe with counts of posts per hour
    """
    df = df.withColumn("local_date",F.from_unixtime(F.col("created_utc"), "yyyy-MM-dd"))
    daily_counts = (df.groupBy("subreddit", "local_date", "local_hour").agg(F.countDistinct("id").alias("num_posts")))
    avg_counts = (daily_counts.groupBy("subreddit", "local_hour").agg(F.avg("num_posts").alias("avg_posts_per_hour")).orderBy("subreddit", "local_hour"))
    avg_counts.show(10, truncate=False)
    return avg_counts

def normalize_city(df, df_cities):
    """
    Normalizing the city by the population.
    @param df: dataframe of reddit data
    @param df_cities: dataframe with cities
    return: dataframe with normalized counts by city population
    """
    # city populations
    populations = {
        "new york": 1574000,
        "los angeles": 3879000,
        "chicago": 2721000,
        "houston": 2390000,   
        "philly": 1574000
    }
    # mapping city to population
    def dict_to_spark_map(d: dict):
        pairs = []
        for k, v in d.items():
            pairs.extend([F.lit(k), F.lit(v)])
        return F.create_map(*pairs)
    pop_map = dict_to_spark_map(populations)
    df = df.join(df_cities.select("subreddit", "city").dropDuplicates(), on="subreddit", how="left")
    # adding the normalized number per population
    df = df.withColumn("population", pop_map.getItem(F.col("city")))
    df = df.withColumn("posts_per_100k",
        (F.col("avg_posts_per_hour") / F.col("population")) * 100000)

    return df

def time_series_plot(df):
    """
    Function to plot the normalized number of posts over the hour of the day.
    @param df: dataframe with local times and counts
    """
    city_hour_df = (
        df.groupBy("city", "local_hour")
          .agg(F.avg("posts_per_100k").alias("avg_posts_city_hour"))
          .orderBy("city", "local_hour")
    )
    city_hour_df = city_hour_df.filter(F.col("city").isin("houston", "new york", "philly", "los angeles", "chicago"))
    # creating pandas dataframe and output folder
    pandas_df = city_hour_df.toPandas()
    pandas_df = pandas_df[pandas_df["city"].notna()]
    os.makedirs("output", exist_ok=True)
    # setting axes limits
    x_min, x_max = 0, 23
    y_min = pandas_df["avg_posts_city_hour"].min()
    y_max = pandas_df["avg_posts_city_hour"].max()
    # adding the project specific color theme
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14,8)
    all_cities = pandas_df['city'].dropna().unique()
    base_colors = plt.cm.Set3(range(12))
    color_indices = [0,2,3,4,5]
    city_color_map = {city: base_colors[color_indices[i]] for i, city in enumerate(all_cities)}

    # plotting all the city lines on one plot
    for city, group in pandas_df.groupby("city"):
        group = group.sort_values("local_hour")
        sns.lineplot(
            data=group,
            x="local_hour",
            y="avg_posts_city_hour",
            marker="o",
            color=city_color_map[city], # color mapping for project
            label=city.title()
        )
    # plot specifications
    plt.title(f"Posts per 100k Residents by Hour — All Cities")
    plt.xlabel("Hour of Day (Local Time)", fontsize=14)
    plt.ylabel("Avg Posts per 100k Residents", fontsize=14)
    plt.grid(True)
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.legend(title='City')
    plt.tight_layout()
    plt.savefig(f"output/time_of_day.png", dpi=120)
    plt.close()

def main():
    """Main function for Time of Dat EDA"""
    # starting the spark session
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    spark = create_spark_session(master_url)

    # reading in the parquet files
    posts_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
    posts_df = read_parqet(spark, posts_file)

    # adding tag, converting to local time, counting number of posts, normalizing
    df_cities = add_city_tag(posts_df)
    df_local = convert_to_timezone(df_cities)
    count_df = count_submissions(df_local)
    norm_df = normalize_city(count_df, df_cities)

    # plotting the time series plots
    time_series_plot(norm_df)
    # stopping the spark session
    spark.stop()

if __name__ == "__main__":
    main()