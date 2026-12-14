"""
Question 7: What are the topics of posts that get the highest scores?
Analysis Type: EDA
Technical Approach:
- Utilize the dataset including all city subreddits
- Extract the score variable which indicates the number of upvotes minus the number of downvotes on the post
- Take the top 10% of posts in terms of score
- Match the post to a pre-specified topic using simple text processing (lowercasing, removing stopwords) and a Regex-based function
- Count the number of posts in the top 10% belonging to each topic category
- Create a bar chart or pie chart that shows the number of proportion of high scoring posts across topics categories
"""

import os
import re
import sys
import time
import logging
import shutil
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StringType, ArrayType

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s,p%(process)s,{%(filename)s:%(lineno)d},%(levelname)s,%(message)s",
)
logger = logging.getLogger(__name__)


def create_spark_session(master_url="local[*]"):
    """Create a Spark session for unique commenters analysis."""
    logger.info("Creating Spark session")
    
    spark = (
        SparkSession.builder
        .appName("Amazon_Reviews_KMeans_Clustering")
        .master(master_url)
        .config("spark.executor.memory", "4g")
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        .config("spark.executor.cores", "2")
        .config("spark.cores.max", "6")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config(
            "spark.hadoop.fs.s3a.aws.credentials.provider",
            "com.amazonaws.auth.InstanceProfileCredentialsProvider"
        )
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .getOrCreate()
    )

    logger.info("Spark session created successfully")
    return spark


def read_parquet(spark, folder_path):
    """Read in a Parquet file into a Spark DataFrame."""
    logger.info(f"Reading parquet data from: {folder_path}")
    df = spark.read.parquet(folder_path)
    total_rows = df.count()
    logger.info(f"Successfully loaded {total_rows:,} rows")
    return df

TOPIC_REGEX = {
    # Food & Drink
    "food": r"\b(restaurant|food|eat|dinner|lunch|brunch|breakfast|cuisine|menu|reservation|chef|dish|dishes)\b",
    "coffee": r"\b(coffee|cafe|espresso|latte|cappuccino|barista|roast|beans)\b",
    "nightlife": r"\b(bar|pub|cocktail|brewery|beer|wine|nightlife|club|happy\s*hour)\b",

    # Events & Arts
    "events": r"\b(event|festival|concert|show|gig|parade|fair|market|meetup|open\s*mic)\b",
    "music_arts": r"\b(music|band|artist|gallery|museum|exhibit|theater|theatre|film|cinema|performance|comedy)\b",

    # Sports
    "sports_pro": r"\b(nfl|nba|mlb|nhl|mls|wnba|stadium|arena|playoffs|super\s*bowl|world\s*series|finals)\b",
    "sports_local": r"\b(game|team|league|rec|pickup|intramural|tournament|match)\b",

    # Housing, Jobs, Education
    "housing": r"\b(rent|rental|apartment|apt|lease|landlord|tenant|roommate|sublet|realtor|zillow|mortgage|hoa|evict|security\s*deposit)\b",
    "jobs_careers": r"\b(job|hiring|hire|career|resume|cv|internship|interview|recruit|offer|salary|compensation|promotion)\b",
    "education": r"\b(school|college|university|campus|professor|teacher|class|course|curriculum|homework|tuition)\b",

    # City Life / Services / Safety
    "transport": r"\b(bus|metro|subway|train|light\s*rail|transit|commute|traffic|parking|toll|bike|biking|bicycle|scooter|rideshare|uber|lyft)\b",
    "city_services": r"\b(dmv|permit|code\s*enforcement|inspection|trash|snow\s*removal|utilities|water\s*main|311|public\s*works)\b",
    "safety_crime": r"\b(crime|shooting|robbery|theft|assault|burglary|homicide|carjacking|crime\s*rate|police|sirens)\b",

    # Government & Politics
    "politics_local": r"\b(council|mayor|city\s*hall|zoning|ordinance|ballot\s*measure|district\s*\d+)\b",
    "politics_national": r"\b(election|vote|voter|senate|congress|president|policy|bill|supreme\s*court|scotus|governor)\b",

    # Health & Weather & Outdoors
    "health_wellness": r"\b(health|clinic|hospital|insurance|fitness|gym|workout|covid|flu|mask|vaccine|mental\s*health)\b",
    "weather": r"\b(weather|storm|snow|rain|flood|heatwave|air\s*quality|smoke|hurricane|tornado|forecast)\b",
    "parks_outdoors": r"\b(park|trail|hike|hiking|outdoors|greenway|picnic|playground|dog\s*park)\b",

    # Shopping & Local Biz
    "shopping_retail": r"\b(shop|shopping|retail|mall|thrift|boutique|marketplace|storefront|sale|grand\s*opening)\b",
    "local_business": r"\b(small\s*business|local\s*business|mom\s*&\s*pop|grand\s*opening|support\s*local)\b",

    # Community / Misc
    "travel_airports": r"\b(airport|flight|tsa|gate|terminal|airfare|delay|cancelled|boarding|luggage)\b",
    "pets_animals": r"\b(pet|dog|cat|puppy|kitten|animal\s*shelter|adopt|adoption|vet|leash)\b",
    "family_parenting": r"\b(parent|parenting|childcare|daycare|kids|family|stroller|pediatric)\b",
    "dating_relationships": r"\b(date|dating|relationship|partner|boyfriend|girlfriend|hinge|tinder|bumble)\b",
    "memes_humor": r"\b(meme|shitpost|shitposting|lol|lmao|funny|joke)\b",
    "questions_help": r"\b(help|advice|recommend|suggest|where\s*can\s*i|how\s*do\s*i)\b",
    "history_architecture": r"\b(history|historic|landmark|architecture|architectural|preservation|heritage)\b",
    "photos_oc": r"\b(oc|photo|photography|pic|picture|shots|selfie)\b",
    "meta_mod": r"\b(mod|moderator|rules|sticky|announcement|psa|automod|ban|unban|removal)\b",
}


def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

clean_text_udf = F.udf(clean_text, StringType())


def preprocess_posts(df):
    """Combine title and body/selftext and clean text."""
    body_col = "body" if "body" in df.columns else ("selftext" if "selftext" in df.columns else None)
    if body_col:
        df = df.withColumn("text", F.concat_ws(" ", F.col("title"), F.col(body_col)))
    else:
        df = df.withColumn("text", F.col("title"))
    df = df.withColumn("clean_text", clean_text_udf("text"))
    return df


def categorize_multi(df, topic_dict):
    """Multi-label categorization"""
    patterns = {t: re.compile(pat) for t, pat in topic_dict.items()}

    def match_topics(text):
        if not text:
            return []
        text = text.lower()
        return [topic for topic, regex in patterns.items() if regex.search(text)]

    match_topics_udf = F.udf(match_topics, ArrayType(StringType()))
    return df.withColumn("topics", match_topics_udf(F.col("clean_text")))

def get_top_10_percent_posts(df, score_col="score"):
    if score_col not in df.columns:
        raise ValueError(f"Column '{score_col}' not found.")
    quantile_90 = df.approxQuantile(score_col, [0.9], 0.01)[0]
    logger.info(f"Top 10% score threshold: {quantile_90}")
    return df.filter(F.col(score_col) >= quantile_90)

def aggregate_multilabel(df_top, csv_out="top10_score_topics.csv"):
    """Explode multi-label topics, aggregate counts, save CSV, and clean temp dir."""
    tmp_dir = "tmp_multilabel"

    df_exploded = df_top.select(F.explode(F.col("topics")).alias("topic"))
    topic_counts_spark = (
        df_exploded.groupBy("topic")
        .agg(F.count("*").alias("count"))
        .orderBy(F.desc("count"))
    )

    # Write temporary Spark CSV
    topic_counts_spark.coalesce(1).write.mode("overwrite").option("header", True).csv(tmp_dir)
    logger.info("Temporary Spark CSV written to tmp_multilabel")

    # Convert to Pandas and save single merged CSV
    topic_counts_pd = topic_counts_spark.toPandas()
    topic_counts_pd["proportion"] = topic_counts_pd["count"] / topic_counts_pd["count"].sum()
    topic_counts_pd.to_csv(csv_out, index=False)
    logger.info(f"Final merged CSV saved to {csv_out}")

    # Cleanup temp directory
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
        logger.info("Temporary folder cleaned up.")

    return topic_counts_pd


def plot_and_save(topic_counts_pd, plot_out="top10_score_topics.png"):
    """Save bar plot of highest score topics."""
    fig, ax = plt.subplots(figsize=(11, 7))
    topic_counts_pd = topic_counts_pd.sort_values("count", ascending=True)
    sns.barplot(x="count", y="topic", data=topic_counts_pd, palette="viridis", ax=ax)
    
    # Add titles with proper positioning
    fig.suptitle("Top 10% Highest Score Posts by Topic", ha='center', fontsize=16, y=0.98)
    fig.text(0.98, 0.01, "Score = Number of Upvotes Minus Downvotes", ha='right', fontsize=10)
    ax.set_xlabel("Number of Posts")
    ax.set_ylabel("Topic")
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])  # Leave room for suptitle
    plt.savefig(plot_out, dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Plot saved to {plot_out}")

def main():
    """Main function for posts score analysis."""
    logger.info("=" * 80)
    logger.info("Starting Reddit Posts Score Analysis")
    logger.info("Question: What are the topics of posts that get the highest scores?")
    logger.info("=" * 80)

    print("=" * 80)
    print("REDDIT POSTS SCORE ANALYSIS")
    print("Question: What are the topics of posts that get the highest scores?")
    print("=" * 80)

    # Get master URL from command line
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    logger.info(f"Using Spark master URL: {master_url}")
    print(f"\nConnecting to Spark: {master_url}")

    overall_start = time.time()
    spark = None

    try:
        spark = create_spark_session(master_url)

        posts_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
        print(f"\nReading data from: {posts_file}")
        posts_df = read_parquet(spark, posts_file)

        print("\nProcessing and categorizing posts by topic...")
        df_prep = preprocess_posts(posts_df)
        df_topic = categorize_multi(df_prep, TOPIC_REGEX)

        print("\nSelecting top 10% posts by engagement score...")
        df_top = get_top_10_percent_posts(df_topic)

        print("\nAggregating and saving topic engagement results...")
        counts_pd = aggregate_multilabel(
            df_top,
            csv_out="top10_engagement_topic_counts_multilabel.csv",
        )

        print("\nGenerating visualizations...")
        plot_and_save(
            counts_pd,
            plot_out="top10_engagement_topic_counts_multilabel.png",
        )

        print("\nAnalysis complete!")
        print("Top 5 topics by engagement:")
        print(counts_pd.head(5).to_string(index=False))

        total_time = time.time() - overall_start
        logger.info(f"Analysis completed successfully in {total_time:.2f} seconds")

    except Exception as e:
        logger.exception(f"Error occurred during analysis: {str(e)}")
        print("\nERROR: Analysis failed")
        print(f"Error message: {str(e)}")
        print("Check logs for details")
        return 1

    finally:
        if spark is not None:
            logger.info("Stopping Spark session")
            spark.stop()
            print("\nSpark session stopped.")

    return 0


if __name__ == "__main__":
    sys.exit(main())