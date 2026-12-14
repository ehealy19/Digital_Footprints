"""
Question 8: What are the most talked about topics in each city?
Analysis Type: NLP
Technical Approach:
- Tokenize text using Spark NLP and generate term frequencies or word embeddings to represent content
- Apply LDA (Latent Dirichlet Allocation) to identify underlying themes in each city
- For each city, determine the top n topics 
- Compare topic distributions across cities to identify shared vs. unique conversation themes
- Create visualizations to display top topics by city
- Expected outcome: Discover which themes (e.g., local politics, housing, sports, nightlife) dominate 
  discussions in each city, revealing geographic differences in online interests and concerns.
"""

import os
import re
import sys
import time
import logging
import shutil
from datetime import datetime
from typing import List, Dict

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, ArrayType, IntegerType
from pyspark.ml.feature import CountVectorizer, IDF, Tokenizer, StopWordsRemover
from pyspark.ml.clustering import LDA
from pyspark.ml import Pipeline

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


# City to subreddit mappings
CITY_SUBREDDITS = {
    "houston": {
        "houston", "HoustonSocials", "HoustonFood", "HoustonPlatonicR4R", "HoustonClassifieds", 
        "Houstonianr4r", "rockets", "HoustonEvents", "Texans", "Houstonphotography", "houstoncirclejerk", 
        "HoustonHistory", "AskHouston", "HoustonBeer", "houstonjobs", "HoustonGardening", 
        "HoustonGuns", "houstongeeks", "HoustonOutlaws", "PokemonGoHouston", "HoustonF1"
    },
    "new york": {
        "nyc", "asknyc", "NYKnicks", "NYYankees", "NYGiants", "newyorkcity", "FoodNYC", 
        "NYStateOfMind", "nyjets", "nycrail", "NewYorkMets", "nycHistory", "newyork", "nyu", 
        "circlejerknyc", "NewYorkIslanders", "columbia", "mets", "RunNYC", "MicromobilityNYC"
    },
    "philly": {
        "philly", "philadelphia", "philadelphiaforall", "PhillyPA", "PhillyPics", "Phillylist", 
        "philadelphiajobs", "phillymeetsup", "SouthPhiladelphia", "phillycirclejerk", 
        "PhiladelphiaHistory", "AskPhilly", "Phillies", "philadelphiamusic", "PhillyStreetArt", 
        "PhiladelphiaFlyers", "philadelphiaeagles", "PhiladelphiaEats", "PhillyUnion", 
        "phillyrunning", "Flyers", "Phillyriders", "Phillywiki2x"
    },
    "los angeles": {
        "AskLosAngeles", "LosAngeles", "lakers", "Dodgers", "LAClippers", "LosAngelesRams", 
        "losangeleskings", "LAFC", "LAGalaxy", "LAlist", "socialhiking", "angelsbaseball", 
        "UCLA", "USC", "FoodLosAngeles", "LosAngelesRealEstate", "LARentals", "MovingToLosAngeles",
        "LosAngelesSocialClub", "CarIndependentLA"
    },
    "chicago": {
        "chicago", "CHICubs", "chicagobulls", "hawks", "chicagofood", "whitesox",
        "ChicagoSuburbs", "chicagobeer", "chicagotrees", "chicagofire",
        "AskChicago", "chicagomusicscene", "chicagojobs", "chicagohousing",
        "ChicagoConcerts", "ChicagoList", "chicagoapartments", "ChicagoFishing",
        "CarFreeChicago", "WindyCity"
    }
}

# City populations (2023 estimates)
CITY_POPULATIONS = {
    "houston": 2302878,
    "new york": 8335897,
    "philly": 1584064,
    "los angeles": 3822238,
    "chicago": 2665039,
}

# Create reverse mapping: subreddit -> city
SUBREDDIT_TO_CITY = {
    subreddit.lower(): city
    for city, subs in CITY_SUBREDDITS.items()
    for subreddit in subs
}


def create_spark_session(master_url="local[*]"):
    """Create a Spark session for NLP topic analysis."""
    logger.info("Creating Spark session")
    
    spark = (
        SparkSession.builder
        .appName("CityTopicsNLP")
        .master(master_url)
        
        # Memory Configuration
        .config("spark.executor.memory", "6g")
        .config("spark.driver.memory", "6g")
        .config("spark.driver.maxResultSize", "3g")
        
        # Executor Configuration
        .config("spark.executor.cores", "2")
        .config("spark.cores.max", "8")
        
        # S3 Configuration
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider", 
                "com.amazonaws.auth.InstanceProfileCredentialsProvider")
        .config("spark.hadoop.fs.s3a.endpoint", "s3.amazonaws.com")
        
        # Performance settings
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        
        .getOrCreate()
    )
    
    logger.info("Spark session created successfully")
    return spark


def read_parquet(spark, folder_path, count_rows=False):
    """Read Parquet data from S3."""
    logger.info(f"Reading parquet data from: {folder_path}")
    df = spark.read.parquet(folder_path)
    if count_rows:
        total_rows = df.count()
        logger.info(f"Successfully loaded {total_rows:,} rows")
    else:
        logger.info("Data loaded successfully (row count skipped)")
    return df


def map_subreddit_to_city(subreddit):
    """Map a subreddit to its city."""
    if subreddit:
        return SUBREDDIT_TO_CITY.get(subreddit.lower(), None)
    return None

map_subreddit_to_city_udf = F.udf(map_subreddit_to_city, StringType())


def add_city_mapping(df):
    """Add city column to dataframe based on subreddit."""
    logger.info("Mapping subreddits to cities")
    
    # Add city column
    df = df.withColumn("city", map_subreddit_to_city_udf(F.col("subreddit")))
    
    # Find and log unmapped subreddits
    unmapped = df.filter(F.col("city").isNull()).select("subreddit").distinct().collect()
    if unmapped:
        logger.warning(f"Found {len(unmapped)} subreddits not mapped to any city:")
        print(f"\n WARNING: {len(unmapped)} subreddits not mapped to any city:")
        for row in unmapped:
            logger.warning(f"  - {row['subreddit']}")
            print(f"  - {row['subreddit']}")
        print()
    
    # Filter out posts that don't map to a city
    total_before = df.count()
    df = df.filter(F.col("city").isNotNull())
    total_after = df.count()
    
    filtered_count = total_before - total_after
    if filtered_count > 0:
        logger.info(f"Filtered out {filtered_count:,} posts from unmapped subreddits")
        print(f"Filtered out {filtered_count:,} posts from unmapped subreddits\n")
    
    # Log city distribution
    city_counts = df.groupBy("city").count().orderBy(F.desc("count")).collect()
    logger.info("Posts per city:")
    print("Posts per city:")
    for row in city_counts:
        logger.info(f"  {row['city']}: {row['count']:,}")
        print(f"  {row['city'].title()}: {row['count']:,}")
    
    return df


def clean_text(text):
    """Clean and normalize text."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)  # Remove URLs
    text = re.sub(r'[^a-z\s]', ' ', text)  # Keep only letters and spaces
    text = re.sub(r'\s+', ' ', text).strip()  # Normalize whitespace
    return text

clean_text_udf = F.udf(clean_text, StringType())


def preprocess_text(df):
    """Combine title and body text, then clean."""
    logger.info("Preprocessing text data")
    
    # Combine title and selftext/body
    body_col = "body" if "body" in df.columns else ("selftext" if "selftext" in df.columns else None)
    if body_col:
        df = df.withColumn("text", F.concat_ws(" ", F.col("title"), F.coalesce(F.col(body_col), F.lit(""))))
    else:
        df = df.withColumn("text", F.col("title"))
    
    # Clean text
    df = df.withColumn("clean_text", clean_text_udf("text"))
    
    # Filter out empty texts
    df = df.filter(F.length(F.col("clean_text")) > 10)
    
    logger.info("Text preprocessing complete")
    return df


def build_lda_model(df, num_topics=10, max_iter=20):
    """Build LDA topic model using Spark MLlib."""
    logger.info(f"Building LDA model with {num_topics} topics")
    
    # Tokenization
    tokenizer = Tokenizer(inputCol="clean_text", outputCol="words")
    
    # Remove stop words
    remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    
    # Count Vectorizer (Term Frequency)
    cv = CountVectorizer(
        inputCol="filtered_words", 
        outputCol="features",
        vocabSize=5000,  # Top 5000 words
        minDF=5.0  # Word must appear in at least 5 documents
    )
    
    # LDA Model
    lda = LDA(
        k=num_topics,
        maxIter=max_iter,
        featuresCol="features",
        seed=42
    )
    
    # Create pipeline
    pipeline = Pipeline(stages=[tokenizer, remover, cv, lda])
    
    # Fit model
    logger.info("Fitting LDA model...")
    model = pipeline.fit(df)
    
    logger.info("LDA model training complete")
    return model


def extract_topics(model, num_words=10):
    """Extract top words for each topic from LDA model."""
    logger.info(f"Extracting top {num_words} words per topic")
    
    # Get the LDA model from pipeline
    lda_model = model.stages[-1]
    
    # Get vocabulary from CountVectorizer
    vocab = model.stages[-2].vocabulary
    
    # Extract topics
    topics = lda_model.describeTopics(maxTermsPerTopic=num_words)
    topics_list = topics.collect()
    
    topic_words = {}
    for idx, topic in enumerate(topics_list):
        words = [vocab[i] for i in topic.termIndices]
        weights = topic.termWeights
        topic_words[f"Topic_{idx}"] = list(zip(words, weights))
    
    return topic_words


def get_city_topic_distribution(df, model):
    """Get topic distribution for each city."""
    logger.info("Calculating topic distributions by city")
    
    # Transform data to get topic distributions
    transformed = model.transform(df)
    
    # Convert sparse vector to array and get dominant topic
    def get_dominant_topic_from_vector(topic_dist):
        """Extract dominant topic from sparse vector."""
        if topic_dist is not None:
            # Convert to dense array and find argmax
            dense_array = topic_dist.toArray()
            return int(dense_array.argmax())
        return None
    
    # Register UDF
    get_dominant_topic_udf = F.udf(get_dominant_topic_from_vector, IntegerType())
    
    # Apply UDF to get dominant topic
    transformed = transformed.withColumn(
        "dominant_topic", 
        get_dominant_topic_udf(F.col("topicDistribution"))
    )
    
    # Aggregate by city and topic
    city_topics = (
        transformed
        .groupBy("city", "dominant_topic")
        .agg(F.count("*").alias("count"))
        .orderBy("city", F.desc("count"))
    )
    
    return city_topics


def save_results(topic_words, city_topics_df, output_dir="output"):
    """Save analysis results to CSV files."""
    logger.info(f"Saving results to {output_dir}")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save topic words
    topics_data = []
    for topic_name, words_weights in topic_words.items():
        for rank, (word, weight) in enumerate(words_weights, 1):
            topics_data.append({
                "topic": topic_name,
                "rank": rank,
                "word": word,
                "weight": float(weight)
            })
    
    topics_df = pd.DataFrame(topics_data)
    topics_df.to_csv(f"{output_dir}/topic_words.csv", index=False)
    logger.info(f"Saved topic words to {output_dir}/topic_words.csv")
    
    # Save city-topic distribution
    city_topics_pd = city_topics_df.toPandas()
    city_topics_pd.to_csv(f"{output_dir}/city_topic_distribution.csv", index=False)
    logger.info(f"Saved city topic distribution to {output_dir}/city_topic_distribution.csv")
    
    return topics_df, city_topics_pd


def plot_top_topics_by_city(city_topics_pd, topic_words_df, output_dir="output", top_n=5):
    """Create visualization of top topics by city."""
    logger.info(f"Creating visualizations for top {top_n} topics per city")
    
    # Get top N topics per city
    top_topics = (
        city_topics_pd
        .sort_values(['city', 'count'], ascending=[True, False])
        .groupby('city')
        .head(top_n)
    )
    
    # Create heatmap
    pivot = top_topics.pivot_table(
        values='count',
        index='city',
        columns='dominant_topic',
        fill_value=0
    )
    
    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(pivot, annot=True, fmt='g', cmap='YlOrRd', ax=ax)
    
    fig.suptitle("Topic Distribution Across Cities", fontsize=16, fontweight='bold', y=0.98)
    ax.set_xlabel("Topic Number")
    ax.set_ylabel("City")
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{output_dir}/city_topics_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved heatmap to {output_dir}/city_topics_heatmap.png")
    
    # Create bar chart for each city
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    cities = sorted(city_topics_pd['city'].unique())
    for idx, city in enumerate(cities):
        city_data = city_topics_pd[city_topics_pd['city'] == city].nlargest(top_n, 'count')
        
        ax = axes[idx]
        ax.barh(city_data['dominant_topic'].astype(str), city_data['count'], color='steelblue')
        ax.set_xlabel('Number of Posts')
        ax.set_ylabel('Topic Number')
        ax.set_title(f'{city.title()}', fontweight='bold')
        ax.invert_yaxis()
    
    # Hide the last subplot if we have fewer than 6 cities
    if len(cities) < 6:
        axes[-1].set_visible(False)
    
    fig.suptitle("Top Topics by City", fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(f"{output_dir}/top_topics_by_city.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved city comparison to {output_dir}/top_topics_by_city.png")
    
    # Create bar chart for top topics overall
    topic_totals = city_topics_pd.groupby('dominant_topic')['count'].sum().sort_values(ascending=False).head(10)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    topic_totals.plot(kind='bar', ax=ax, color='steelblue')
    
    ax.set_title("Top 10 Most Discussed Topics Across All Cities", fontsize=14, fontweight='bold')
    ax.set_xlabel("Topic Number")
    ax.set_ylabel("Number of Posts")
    ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/top_topics_overall.png", dpi=200, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved bar chart to {output_dir}/top_topics_overall.png")


def print_topic_summary(topic_words, city_topics_pd):
    """Print summary of topics and their distribution."""
    print("\n" + "=" * 80)
    print("TOPIC MODELING RESULTS")
    print("=" * 80)
    
    print("\nTop words for each topic:")
    for topic_name, words_weights in topic_words.items():
        top_5_words = [word for word, _ in words_weights[:5]]
        print(f"  {topic_name}: {', '.join(top_5_words)}")
    
    print("\nTop 3 topics by city:")
    for city in sorted(city_topics_pd['city'].unique()):
        city_data = city_topics_pd[city_topics_pd['city'] == city].nlargest(3, 'count')
        topics_info = [f"Topic {row['dominant_topic']} ({row['count']} posts)" 
                       for _, row in city_data.iterrows()]
        print(f"  {city.title()}: {', '.join(topics_info)}")
    
    # Print city statistics
    print("\nCity post counts:")
    city_totals = city_topics_pd.groupby('city')['count'].sum().sort_values(ascending=False)
    for city, total in city_totals.items():
        print(f"  {city.title()}: {total:,} posts")
    
    print("\n" + "=" * 80)


def main():
    """Main function for city topics NLP analysis."""
    logger.info("=" * 80)
    logger.info("Starting City Topics NLP Analysis")
    logger.info("Question: What are the most talked about topics in each city?")
    logger.info("=" * 80)
    
    print("=" * 80)
    print("CITY TOPICS NLP ANALYSIS")
    print("Question: What are the most talked about topics in each city?")
    print("=" * 80)
    
    # Get master URL from command line
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    
    # Validate master URL
    if master_url.startswith("spark://") and ":7077" in master_url:
        # Extract IP from spark://IP:7077
        if master_url == "spark://:7077":
            print("\nERROR: Invalid master URL - missing IP address")
            print("Usage: python city_topics.py spark://MASTER_PUBLIC_IP:7077")
            return 1
    
    logger.info(f"Using Spark master URL: {master_url}")
    print(f"\nConnecting to Spark: {master_url}")
    
    overall_start = time.time()
    spark = None
    
    try:
        spark = create_spark_session(master_url)
        
        # Verify Spark context is active
        if spark.sparkContext._jsc is None:
            raise Exception("Spark context failed to initialize properly")
        
        logger.info(f"Spark version: {spark.version}")
        print(f"Spark session active: {spark.sparkContext.appName}")
        
        # Read data
        posts_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
        print(f"\nReading data from: {posts_file}")
        posts_df = read_parquet(spark, posts_file)
        
        # Map subreddits to cities
        print("\nMapping subreddits to cities...")
        posts_df = add_city_mapping(posts_df)
        
        # Preprocess text
        print("\nPreprocessing text data...")
        processed_df = preprocess_text(posts_df)
        
        # Build LDA model
        print("\nBuilding LDA topic model (this may take several minutes)...")
        num_topics = 15  # Number of topics to identify
        lda_model = build_lda_model(processed_df, num_topics=num_topics)
        
        # Extract topics
        print("\nExtracting topic keywords...")
        topic_words = extract_topics(lda_model, num_words=10)
        
        # Get city-topic distribution
        print("\nCalculating topic distributions by city...")
        city_topics_df = get_city_topic_distribution(processed_df, lda_model)
        
        # Save results
        print("\nSaving results...")
        topics_pd, city_topics_pd = save_results(topic_words, city_topics_df)
        
        # Create visualizations
        print("\nGenerating visualizations...")
        plot_top_topics_by_city(city_topics_pd, topics_pd)
        
        # Print summary
        print_topic_summary(topic_words, city_topics_pd)
        
        print("\nAnalysis complete!")
        print("Results saved to 'output/' directory")
        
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