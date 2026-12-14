"""
Task: Vulgar Language Analysis by City

This script performs NLP analysis on Reddit comment and submission data to determine 
which city uses the most vulgar language, normalized by population.

Dataset: Reddit City Subreddits Comments + Submissions
"""

import sys
import os
import re
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, FloatType, ArrayType, StringType
import pandas as pd
import matplotlib.pyplot as plt
import logging
from sparknlp.base import DocumentAssembler, Finisher
from sparknlp.annotator import Tokenizer, Normalizer
from pyspark.ml import Pipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

def create_spark_session(master_url="local[*]"):
    """Create a Spark session with NLP support"""
    logger.info("Creating Spark session")
    
    spark = (
        SparkSession.builder
        .appName("VulgarLanguageAnalysis")
        .master(master_url)
        
        # Memory Configuration
        .config("spark.executor.memory", "4g")
        .config("spark.driver.memory", "4g")
        .config("spark.driver.maxResultSize", "2g")
        
        # Executor Configuration
        .config("spark.executor.cores", "2")
        .config("spark.cores.max", "6")
        
        # S3 Configuration
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider", 
                "com.amazonaws.auth.InstanceProfileCredentialsProvider")
        .config("spark.hadoop.fs.s3a.endpoint", "s3.amazonaws.com")
        
        # Spark NLP Configuration
        .config("spark.jars.packages", 
                "com.johnsnowlabs.nlp:spark-nlp_2.12:5.1.3,"
                "org.apache.hadoop:hadoop-aws:3.3.4,"
                "com.amazonaws:aws-java-sdk-bundle:1.12.262")
        
        # Performance settings
        .config("spark.kryoserializer.buffer.max", "2000M")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        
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

def combine_comments_and_submissions(spark, comments_path, submissions_path):
    """
    Read and combine both comments and submissions data.
    
    Comments have 'body' field for text content.
    Submissions have 'selftext' field for text content.
    
    We'll create a unified 'text' column and 'content_type' column.
    
    Returns:
        Spark DataFrame with combined data containing: subreddit, author, text, content_type
    """
    logger.info("Reading comments and submissions data...")
    
    # Read both datasets
    comments_df = read_parquet(spark, comments_path)
    submissions_df = read_parquet(spark, submissions_path)
    
    # Process comments: select needed columns and rename 'body' to 'text'
    comments_subset = (
        comments_df
        .select(
            F.col("subreddit"),
            F.col("author"),
            F.col("body").alias("text"),
            F.col("id")
        )
        .withColumn("content_type", F.lit("comment"))
    )
    
    # Process submissions: select needed columns and rename 'selftext' to 'text'
    submissions_subset = (
        submissions_df
        .select(
            F.col("subreddit"),
            F.col("author"),
            F.col("selftext").alias("text"),
            F.col("id")
        )
        .withColumn("content_type", F.lit("submission"))
    )
    
    # Union them together
    logger.info("Combining comments and submissions...")
    combined_df = comments_subset.union(submissions_subset)
    
    total_combined = combined_df.count()
    logger.info(f"Combined dataset contains {total_combined:,} total items (comments + submissions)")
    
    # Filter out deleted/removed authors and empty/null text
    combined_df = combined_df.filter(
        (F.col("author").isNotNull()) & 
        (F.col("author") != "[deleted]") & 
        (F.col("author") != "[removed]") &
        (F.col("text").isNotNull()) &
        (F.length(F.trim(F.col("text"))) > 0)
    )
    
    clean_count = combined_df.count()
    logger.info(f"Filtered to {clean_count:,} items with valid authors and text")
    
    return combined_df

def add_city_tag(df, subreddit_col="subreddit"):
    """Add city tags to dataframe based on subreddit"""
    logger.info("Adding city tags to data")
    
    CITY_SUBREDDITS = {
        "houston": {
            "houstons", "HoustonSocials", "HoustonFood", "HoustonPlatonicR4R", 
            "HoustonClassifieds", "Houstonianr4r", "HoustonEvents", "HoustonTexas", 
            "Houstonphotography", "houstoncirclejerk", "HoustonHistory", "AskHouston", 
            "HoustonBeer", "houstonjobs", "HoustonGardening", "HoustonGuns", 
            "houstongeeks", "HoustonOutlaws", "PokemonGoHouston", "HoustonF1"
        },
        "new york": {
            "nyc", "asknyc", "NYKnicks", "NYYankees", "NYGiants", "newyorkcity", 
            "FoodNYC", "NYStateOfMind", "nyjets", "nycrail", "NewYorkMets", 
            "nycHistory", "newyork", "nyu", "circlejerknyc", "NewYorkIslanders", 
            "columbia", "mets", "RunNYC", "MicromobilityNYC"
        },
        "philly": {
            "philly", "philadelphia", "philadelphiaforall", "PhillyPA", "PhillyPics", 
            "Phillylist", "philadelphiajobs", "phillymeetsup", "SouthPhiladelphia", 
            "phillycirclejerk", "PhiladelphiaHistory", "AskPhilly", "Phillies", 
            "philadelphiamusic", "PhillyStreetArt", "PhiladelphiaFlyers", 
            "philadelphiaeagles", "PhiladelphiaEats", "PhillyUnion", "phillyrunning", 
            "Flyers", "Phillyriders", "Phillywiki2x"
        },
        "los angeles": {
            "AskLosAngeles", "LosAngeles", "lakers", "Dodgers", "LAClippers", 
            "LosAngelesRams", "losangeleskings", "LAFC", "LAGalaxy", "LAlist",
            "socialhiking", "angelsbaseball", "UCLA", "USC", "FoodLosAngeles",
            "LosAngelesRealEstate", "LARentals", "MovingToLosAngeles",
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

    df_with_city = df.withColumn(
        "city",
        F.coalesce(mapping_expr.getItem(F.col(subreddit_col)), F.lit("other"))
    ).filter(F.col("city") != "other")
    
    city_count = df_with_city.count()
    logger.info(f"Filtered to {city_count:,} items from the 5 target cities")
    
    return df_with_city

def get_profanity_lexicon(file_path="bad_word.txt"):
    """
    Read profanity words and phrases from a text file.
    Returns both single words and multi-word phrases separately.
    
    Args:
        file_path: Path to the profanity word list file
        
    Returns:
        Tuple of (single_words_set, multi_word_phrases_set)
    """
    single_words = set()
    multi_word_phrases = set()
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                phrase = line.strip().lower()
                
                if not phrase:  # Skip empty lines
                    continue
                
                # Check if it's a multi-word phrase
                if ' ' in phrase:
                    # Clean the phrase but keep spaces
                    cleaned_phrase = re.sub(r'[^a-z\s]', '', phrase)
                    cleaned_phrase = ' '.join(cleaned_phrase.split())  # Normalize whitespace
                    if cleaned_phrase:
                        multi_word_phrases.add(cleaned_phrase)
                else:
                    # Single word - remove all non-alphabetic characters
                    word = re.sub(r'[^a-z]', '', phrase)
                    if word and len(word) > 1:  # Ignore single letters
                        single_words.add(word)
        
        logger.info(f"Loaded {len(single_words)} single-word profanity terms")
        logger.info(f"Loaded {len(multi_word_phrases)} multi-word profanity phrases")
        
    except FileNotFoundError:
        logger.warning(f"Warning: {file_path} not found. Using empty profanity lists.")
        print(f"Please ensure {file_path} is in the same directory as the script.")
    except Exception as e:
        logger.error(f"Error reading profanity file: {str(e)}")
    
    return single_words, multi_word_phrases

def build_nlp_pipeline():
    """
    Build Spark NLP pipeline for text preprocessing
    Simple pipeline for vulgarity detection - just tokenize and normalize
    """
    logger.info("Building NLP pipeline")
    
    # Convert text to document format
    document_assembler = DocumentAssembler() \
        .setInputCol("text") \
        .setOutputCol("document")
    
    # Tokenize
    tokenizer = Tokenizer() \
        .setInputCols(["document"]) \
        .setOutputCol("token")
    
    # Normalize tokens (lowercase and clean)
    normalizer = Normalizer() \
        .setInputCols(["token"]) \
        .setOutputCol("normalized") \
        .setLowercase(True) \
        .setCleanupPatterns(["""[^\w\s]"""])  # Remove punctuation
    
    # Extract results
    finisher = Finisher() \
        .setInputCols(["normalized"]) \
        .setOutputCols(["tokens"]) \
        .setOutputAsArray(True) \
        .setCleanAnnotations(False)
    
    # Create simple pipeline (no stopwords removal or lemmatization needed for vulgarity counting)
    pipeline = Pipeline(stages=[
        document_assembler,
        tokenizer,
        normalizer,
        finisher
    ])
    
    return pipeline

def apply_nlp_pipeline(df):
    """Apply NLP preprocessing pipeline to text content"""
    logger.info("Applying NLP pipeline to process text...")
    
    pipeline = build_nlp_pipeline()
    processed_df = pipeline.fit(df).transform(df)
    
    # Select relevant columns
    result_df = processed_df.select(
        'id',
        'subreddit',
        'city',
        'content_type',
        'text',
        'tokens'
    )
    
    logger.info("NLP pipeline applied successfully")
    return result_df

def count_vulgar_words(df):
    """
    Count vulgar words and phrases in each item using the profanity lexicon.
    Checks both individual tokens and the original text for multi-word phrases.
    """
    logger.info("Counting vulgar words and phrases in text...")
    
    single_words, multi_word_phrases = get_profanity_lexicon()
    
    # Broadcast both sets to all workers
    spark_context = df.sparkSession.sparkContext
    single_words_broadcast = spark_context.broadcast(single_words)
    phrases_broadcast = spark_context.broadcast(multi_word_phrases)
    
    # UDF to count all vulgarity (single words + phrases)
    def count_total_profanity(tokens, text):
        if tokens is None or text is None:
            return 0
        
        # Count single words
        profanity = single_words_broadcast.value
        single_count = sum(1 for token in tokens if token.lower() in profanity)
        
        # Count phrases
        text_lower = text.lower()
        phrases = phrases_broadcast.value
        phrase_count = sum(text_lower.count(phrase) for phrase in phrases)
        
        return single_count + phrase_count
    
    # UDF to count total words
    def count_total_words(tokens):
        if tokens is None:
            return 0
        return len(tokens)
    
    # UDF to get list of vulgar content found (for debugging/analysis)
    def get_vulgar_content_found(tokens, text):
        if tokens is None or text is None:
            return []
        
        found = []
        
        # Get single words
        profanity = single_words_broadcast.value
        found.extend([token for token in tokens if token.lower() in profanity])
        
        # Get phrases
        text_lower = text.lower()
        phrases = phrases_broadcast.value
        found.extend([phrase for phrase in phrases if phrase in text_lower])
        
        return found
    
    # Register UDFs
    count_vulgar_udf = F.udf(count_total_profanity, IntegerType())
    count_total_udf = F.udf(count_total_words, IntegerType())
    get_vulgar_udf = F.udf(get_vulgar_content_found, ArrayType(StringType()))
    
    # Apply UDFs
    df = df.withColumn("vulgar_count", count_vulgar_udf(F.col("tokens"), F.col("text")))
    df = df.withColumn("total_words", count_total_udf(F.col("tokens")))
    df = df.withColumn("vulgar_content_found", get_vulgar_udf(F.col("tokens"), F.col("text")))
    
    logger.info("Vulgar word and phrase counting complete")
    return df

def aggregate_by_city(df):
    """
    Aggregate vulgarity metrics by city
    """
    logger.info("Aggregating vulgarity metrics by city...")
    
    city_stats = df.groupBy("city").agg(
        F.sum("vulgar_count").alias("total_vulgar_words"),
        F.sum("total_words").alias("total_words"),
        F.count("id").alias("total_items"),
        F.sum(F.when(F.col("content_type") == "comment", 1).otherwise(0)).alias("total_comments"),
        F.sum(F.when(F.col("content_type") == "submission", 1).otherwise(0)).alias("total_submissions")
    )
    
    # Calculate vulgarity rate
    city_stats = city_stats.withColumn(
        "vulgarity_rate",
        (F.col("total_vulgar_words") / F.col("total_words")) * 100
    )
    
    # Calculate vulgar words per item
    city_stats = city_stats.withColumn(
        "vulgar_per_item",
        F.col("total_vulgar_words") / F.col("total_items")
    )
    
    logger.info("Aggregation complete")
    return city_stats.orderBy(F.desc("vulgarity_rate"))

def normalize_by_population(df):
    """
    Normalize vulgarity metrics by city population
    """
    logger.info("Normalizing metrics by population...")
    
    populations = {
        "new york": 8335897,
        "los angeles": 3822238,
        "chicago": 2665039,
        "houston": 2302878,   
        "philly": 1584064
    }
    
    def dict_to_spark_map(d: dict):
        pairs = []
        for k, v in d.items():
            pairs.extend([F.lit(k), F.lit(v)])
        return F.create_map(*pairs)
    
    pop_map = dict_to_spark_map(populations)
    
    df = df.withColumn("population", pop_map.getItem(F.col("city")))
    df = df.withColumn(
        "vulgar_per_100k",
        (F.col("total_vulgar_words") / F.col("population")) * 100000
    )
    df = df.withColumn(
        "items_per_100k",
        (F.col("total_items") / F.col("population")) * 100000
    )
    
    logger.info("Normalization complete")
    return df

def save_results(df):
    """
    Save results to CSV and create separate visualizations
    """
    logger.info("Saving results and creating visualizations...")
    
    os.makedirs("output", exist_ok=True)
    
    # Convert to Pandas for easier manipulation
    pandas_df = df.toPandas()
    
    # Save CSV
    pandas_df.to_csv("output/vulgarity_by_city.csv", index=False)
    logger.info("Saved CSV to output/vulgarity_by_city.csv")
    
    # Create separate visualizations
    
    # Graph 1: Vulgarity Rate by City
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    pandas_df_sorted = pandas_df.sort_values("vulgarity_rate", ascending=True)
    ax1.barh(pandas_df_sorted["city"], pandas_df_sorted["vulgarity_rate"], color='coral')
    ax1.set_xlabel("Vulgarity Rate (%)", fontweight='bold', fontsize=12)
    ax1.set_ylabel("City", fontweight='bold', fontsize=12)
    ax1.set_title("Vulgarity Rate by City", fontweight='bold', fontsize=14, pad=15)
    ax1.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/vulgarity_rate.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved vulgarity rate graph to output/vulgarity_rate.png")
    
    # Graph 2: Vulgar Words per Item
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    pandas_df_sorted = pandas_df.sort_values("vulgar_per_item", ascending=True)
    ax2.barh(pandas_df_sorted["city"], pandas_df_sorted["vulgar_per_item"], color='salmon')
    ax2.set_xlabel("Vulgar Words per Item", fontweight='bold', fontsize=12)
    ax2.set_ylabel("City", fontweight='bold', fontsize=12)
    ax2.set_title("Vulgar Words per Item by City", fontweight='bold', fontsize=14, pad=15)
    ax2.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/vulgar_per_item.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved vulgar per item graph to output/vulgar_per_item.png")
    
    # Graph 3: Population-Normalized Vulgar Words
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    pandas_df_sorted = pandas_df.sort_values("vulgar_per_100k", ascending=True)
    ax3.barh(pandas_df_sorted["city"], pandas_df_sorted["vulgar_per_100k"], color='indianred')
    ax3.set_xlabel("Vulgar Words per 100k Residents", fontweight='bold', fontsize=12)
    ax3.set_ylabel("City", fontweight='bold', fontsize=12)
    ax3.set_title("Vulgar Words per 100k Residents", fontweight='bold', fontsize=14, pad=15)
    ax3.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/vulgar_per_100k.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved population-normalized graph to output/vulgar_per_100k.png")
    
    # Print results
    print("\n" + "="*80)
    print("VULGARITY ANALYSIS RESULTS")
    print("="*80)
    print(pandas_df.to_string(index=False))
    print("="*80)
    print(f"\nResults saved to output/vulgarity_by_city.csv")
    print(f"Visualizations saved:")
    print(f"  - output/vulgarity_rate.png")
    print(f"  - output/vulgar_per_item.png")
    print(f"  - output/vulgar_per_100k.png")

def main():
    """Main function"""
    logger.info("Starting Vulgar Language Analysis")
    print("="*80)
    print("VULGAR LANGUAGE ANALYSIS BY CITY")
    print("Question 4: Which city uses the most vulgar language?")
    print("="*80)
    
    # Starting the spark session
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    logger.info(f"Using Spark master URL: {master_url}")
    print(f"\nConnecting to Spark: {master_url}\n")
    
    spark = None
    
    try:
        # Create Spark session
        spark = create_spark_session(master_url)
        
        # Read and combine comments and submissions
        comments_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/comments/"
        submissions_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
        
        print(f"Reading data from:")
        print(f"  - Comments: {comments_file}")
        print(f"  - Submissions: {submissions_file}\n")
        
        combined_df = combine_comments_and_submissions(spark, comments_file, submissions_file)
        
        print("Adding city tags...")
        df_cities = add_city_tag(combined_df)
        
        print("Applying NLP pipeline...")
        df_processed = apply_nlp_pipeline(df_cities)
        
        print("Counting vulgar words and phrases...")
        df_vulgar = count_vulgar_words(df_processed)
        
        print("Aggregating by city...")
        city_stats = aggregate_by_city(df_vulgar)
        
        print("Normalizing by population...")
        normalized_stats = normalize_by_population(city_stats)
        
        print("Saving results...")
        save_results(normalized_stats)
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE")
        print("="*80 + "\n")
        success = True
        
    except Exception as e:
        logger.exception(f"Error in analysis: {str(e)}")
        print(f"\nERROR: Analysis failed")
        print(f"Error message: {str(e)}")
        import traceback
        traceback.print_exc()
        success = False
    
    finally:
        if spark is not None:
            logger.info("Stopping Spark session")
            spark.stop()
            print("\nSpark session stopped.")
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())