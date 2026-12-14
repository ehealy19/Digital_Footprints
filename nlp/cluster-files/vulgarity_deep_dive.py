"""
Task: Deep Dive Vulgarity Analysis

This script performs advanced vulgarity analysis including:
1. Engagement correlation (vulgar posts vs scores)
2. Subreddit-level vulgarity ranking (normalized by post count and word count)
3. Vulgar word diversity index by city
4. Creative vs standard vulgarity patterns

Normalization Strategy:
- Subreddit rankings use vulgarity_rate (vulgar words / total words * 100)
  This ensures fair comparison regardless of subreddit size
- Also calculates vulgar_words_per_100_posts for additional normalized metric
- Minimum 100 posts required for a subreddit to be included (statistical significance)

Dataset: Reddit City Subreddits Comments + Submissions
"""

import sys
import os
import re
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, FloatType, ArrayType, StringType, DoubleType
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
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
        .appName("VulgarityDeepDive")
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
    Keep score for engagement analysis.
    """
    logger.info("Reading comments and submissions data...")

    comments_df = read_parquet(spark, comments_path)
    submissions_df = read_parquet(spark, submissions_path)

    # Process comments: keep score
    comments_subset = (
        comments_df
        .select(
            F.col("subreddit"),
            F.col("author"),
            F.col("body").alias("text"),
            F.col("id"),
            F.col("score").cast(IntegerType())
        )
        .withColumn("content_type", F.lit("comment"))
    )

    # Process submissions: keep score
    submissions_subset = (
        submissions_df
        .select(
            F.col("subreddit"),
            F.col("author"),
            F.col("selftext").alias("text"),
            F.col("id"),
            F.col("score").cast(IntegerType())
        )
        .withColumn("content_type", F.lit("submission"))
    )

    logger.info("Combining comments and submissions...")
    combined_df = comments_subset.union(submissions_subset)

    # Filter out deleted/removed authors and empty/null text
    combined_df = combined_df.filter(
        (F.col("author").isNotNull()) &
        (F.col("author") != "[deleted]") &
        (F.col("author") != "[removed]") &
        (F.col("text").isNotNull()) &
        (F.length(F.trim(F.col("text"))) > 0) &
        (F.col("score").isNotNull())  # Need valid scores
    )

    clean_count = combined_df.count()
    logger.info(f"Filtered to {clean_count:,} items with valid authors, text, and scores")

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
    """Read profanity words from a text file"""
    single_words = set()
    multi_word_phrases = set()

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                phrase = line.strip().lower()

                if not phrase:
                    continue

                if ' ' in phrase:
                    cleaned_phrase = re.sub(r'[^a-z\s]', '', phrase)
                    cleaned_phrase = ' '.join(cleaned_phrase.split())
                    if cleaned_phrase:
                        multi_word_phrases.add(cleaned_phrase)
                else:
                    word = re.sub(r'[^a-z]', '', phrase)
                    if word and len(word) > 1:
                        single_words.add(word)

        logger.info(f"Loaded {len(single_words)} single-word profanity terms")
        logger.info(f"Loaded {len(multi_word_phrases)} multi-word profanity phrases")

    except FileNotFoundError:
        logger.warning(f"Warning: {file_path} not found. Using empty profanity lists.")
    except Exception as e:
        logger.error(f"Error reading profanity file: {str(e)}")

    return single_words, multi_word_phrases

def build_nlp_pipeline():
    """Build Spark NLP pipeline for text preprocessing"""
    logger.info("Building NLP pipeline")

    document_assembler = DocumentAssembler() \
        .setInputCol("text") \
        .setOutputCol("document")

    tokenizer = Tokenizer() \
        .setInputCols(["document"]) \
        .setOutputCol("token")

    normalizer = Normalizer() \
        .setInputCols(["token"]) \
        .setOutputCol("normalized") \
        .setLowercase(True) \
        .setCleanupPatterns(["""[^\w\s]"""])

    finisher = Finisher() \
        .setInputCols(["normalized"]) \
        .setOutputCols(["tokens"]) \
        .setOutputAsArray(True) \
        .setCleanAnnotations(False)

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

    result_df = processed_df.select(
        'id',
        'subreddit',
        'city',
        'content_type',
        'text',
        'tokens',
        'score'
    )

    logger.info("NLP pipeline applied successfully")
    return result_df

def count_vulgar_words(df):
    """
    Count vulgar words and extract them for detailed analysis.
    Includes vulgarity metrics and the actual words found.
    """
    logger.info("Counting vulgar words and extracting details...")

    single_words, multi_word_phrases = get_profanity_lexicon()

    # Broadcast both sets to all workers
    spark_context = df.sparkSession.sparkContext
    single_words_broadcast = spark_context.broadcast(single_words)
    phrases_broadcast = spark_context.broadcast(multi_word_phrases)

    # UDF to count total profanity
    def count_total_profanity(tokens, text):
        if tokens is None or text is None:
            return 0

        profanity = single_words_broadcast.value
        single_count = sum(1 for token in tokens if token.lower() in profanity)

        text_lower = text.lower()
        phrases = phrases_broadcast.value
        phrase_count = sum(text_lower.count(phrase) for phrase in phrases)

        return single_count + phrase_count

    # UDF to count total words
    def count_total_words(tokens):
        if tokens is None:
            return 0
        return len(tokens)

    # UDF to get list of vulgar words found
    def get_vulgar_words_list(tokens, text):
        if tokens is None or text is None:
            return []

        results = []

        profanity = single_words_broadcast.value
        for token in tokens:
            if token.lower() in profanity:
                results.append(token.lower())

        text_lower = text.lower()
        phrases = phrases_broadcast.value
        for phrase in phrases:
            count = text_lower.count(phrase)
            for _ in range(count):
                results.append(phrase)

        return results

    # UDF to count unique vulgar words
    def count_unique_vulgar_words(tokens, text):
        words_list = get_vulgar_words_list(tokens, text)
        return len(set(words_list))

    # Register UDFs
    count_vulgar_udf = F.udf(count_total_profanity, IntegerType())
    count_total_udf = F.udf(count_total_words, IntegerType())
    get_vulgar_udf = F.udf(get_vulgar_words_list, ArrayType(StringType()))
    count_unique_udf = F.udf(count_unique_vulgar_words, IntegerType())

    # Apply UDFs
    df = df.withColumn("vulgar_count", count_vulgar_udf(F.col("tokens"), F.col("text")))
    df = df.withColumn("total_words", count_total_udf(F.col("tokens")))
    df = df.withColumn("vulgar_words_list", get_vulgar_udf(F.col("tokens"), F.col("text")))
    df = df.withColumn("unique_vulgar_count", count_unique_udf(F.col("tokens"), F.col("text")))

    # Add binary flag for whether post contains vulgarity
    df = df.withColumn("is_vulgar", F.when(F.col("vulgar_count") > 0, 1).otherwise(0))

    logger.info("Vulgar word counting complete")
    return df

# ============================================================================
# ANALYSIS 1: ENGAGEMENT CORRELATION
# ============================================================================

def analyze_engagement_correlation(df):
    """
    Analyze relationship between vulgarity and post scores.
    """
    logger.info("Analyzing engagement correlation...")

    # Create vulgarity categories
    df = df.withColumn(
        "vulgarity_category",
        F.when(F.col("vulgar_count") == 0, "none")
        .when(F.col("vulgar_count") <= 2, "low")
        .when(F.col("vulgar_count") <= 5, "medium")
        .otherwise("high")
    )

    # Overall statistics by vulgarity level
    engagement_stats = df.groupBy("vulgarity_category").agg(
        F.avg("score").alias("avg_score"),
        F.expr("percentile(score, 0.5)").alias("median_score"),
        F.stddev("score").alias("stddev_score"),
        F.count("*").alias("count")
    ).orderBy("vulgarity_category")

    # By city
    city_engagement = df.groupBy("city", "vulgarity_category").agg(
        F.avg("score").alias("avg_score"),
        F.expr("percentile(score, 0.5)").alias("median_score"),
        F.count("*").alias("count")
    ).orderBy("city", "vulgarity_category")

    # By content type
    type_engagement = df.groupBy("content_type", "vulgarity_category").agg(
        F.avg("score").alias("avg_score"),
        F.expr("percentile(score, 0.5)").alias("median_score"),
        F.count("*").alias("count")
    ).orderBy("content_type", "vulgarity_category")

    logger.info("Engagement correlation analysis complete")
    return engagement_stats, city_engagement, type_engagement

# ============================================================================
# ANALYSIS 2: SUBREDDIT-LEVEL RANKING
# ============================================================================

def analyze_subreddit_vulgarity(df):
    """
    Rank subreddits by vulgarity metrics.
    Normalized by number of posts to ensure fair comparison.
    """
    logger.info("Analyzing subreddit-level vulgarity...")

    subreddit_stats = df.groupBy("city", "subreddit").agg(
        F.sum("vulgar_count").alias("total_vulgar_words"),
        F.sum("total_words").alias("total_words"),
        F.count("id").alias("total_posts"),
        F.avg("vulgar_count").alias("avg_vulgar_per_post"),
        F.sum(F.when(F.col("is_vulgar") == 1, 1).otherwise(0)).alias("vulgar_posts"),
        F.avg("score").alias("avg_score")
    )

    # Calculate vulgarity rate (normalized by total words)
    subreddit_stats = subreddit_stats.withColumn(
        "vulgarity_rate",
        (F.col("total_vulgar_words") / F.col("total_words")) * 100
    )

    # Calculate percentage of posts that contain vulgarity (normalized by post count)
    subreddit_stats = subreddit_stats.withColumn(
        "vulgar_post_percentage",
        (F.col("vulgar_posts") / F.col("total_posts")) * 100
    )

    # Calculate vulgar words per 100 posts (normalized rate)
    subreddit_stats = subreddit_stats.withColumn(
        "vulgar_words_per_100_posts",
        (F.col("total_vulgar_words") / F.col("total_posts")) * 100
    )

    # Filter to subreddits with meaningful sample size (at least 100 posts)
    subreddit_stats = subreddit_stats.filter(F.col("total_posts") >= 100)

    # Add rank within each city (by vulgarity rate, which is already normalized)
    from pyspark.sql.window import Window
    window_spec = Window.partitionBy("city").orderBy(F.desc("vulgarity_rate"))
    subreddit_stats = subreddit_stats.withColumn("rank", F.row_number().over(window_spec))

    # Also add overall rank across all subreddits
    overall_window = Window.orderBy(F.desc("vulgarity_rate"))
    subreddit_stats = subreddit_stats.withColumn("overall_rank", F.row_number().over(overall_window))

    logger.info("Subreddit vulgarity analysis complete")
    return subreddit_stats

# ============================================================================
# ANALYSIS 3: DIVERSITY INDEX
# ============================================================================

def calculate_diversity_index(df):
    """
    Calculate diversity metrics for vulgar word usage by city.
    Uses Shannon Diversity Index (entropy) to measure variety.
    """
    logger.info("Calculating vulgar word diversity index...")

    # Explode vulgar words list
    df_exploded = df.filter(F.size(F.col("vulgar_words_list")) > 0).select(
        "city",
        F.explode("vulgar_words_list").alias("vulgar_word")
    )

    # Count occurrences of each word in each city
    word_counts_by_city = df_exploded.groupBy("city", "vulgar_word").agg(
        F.count("*").alias("count")
    )

    # Calculate total vulgar words per city
    city_totals = word_counts_by_city.groupBy("city").agg(
        F.sum("count").alias("total_vulgar_words")
    )

    # Join to get proportions
    word_proportions = word_counts_by_city.join(city_totals, "city")
    word_proportions = word_proportions.withColumn(
        "proportion",
        F.col("count") / F.col("total_vulgar_words")
    )

    # Calculate Shannon entropy: H = -sum(p * log(p))
    word_proportions = word_proportions.withColumn(
        "entropy_component",
        -F.col("proportion") * F.log(F.col("proportion"))
    )

    # Sum entropy components by city
    diversity_index = word_proportions.groupBy("city").agg(
        F.sum("entropy_component").alias("shannon_diversity_index"),
        F.count("vulgar_word").alias("unique_vulgar_words"),
        F.first("total_vulgar_words").alias("total_vulgar_words")
    )

    # Calculate evenness (normalized entropy)
    diversity_index = diversity_index.withColumn(
        "evenness",
        F.col("shannon_diversity_index") / F.log(F.col("unique_vulgar_words"))
    )

    logger.info("Diversity index calculation complete")
    return diversity_index, word_counts_by_city

# ============================================================================
# ANALYSIS 4: CREATIVE VS STANDARD VULGARITY
# ============================================================================

def analyze_creative_vs_standard(df, word_counts_by_city):
    """
    Compare creative (rare) vs standard (common) vulgarity usage.
    Standard = top 15 most common vulgar words overall
    Creative = everything else
    """
    logger.info("Analyzing creative vs standard vulgarity...")

    # Get overall most common vulgar words (standard profanity)
    overall_word_counts = word_counts_by_city.groupBy("vulgar_word").agg(
        F.sum("count").alias("total_count")
    ).orderBy(F.desc("total_count"))

    # Get top 15 as "standard" profanity
    standard_words = [row['vulgar_word'] for row in overall_word_counts.limit(15).collect()]

    # Broadcast standard words
    spark_context = df.sparkSession.sparkContext
    standard_words_broadcast = spark_context.broadcast(set(standard_words))

    # UDF to categorize words
    def categorize_vulgar_words(words_list):
        if not words_list:
            return {"standard": 0, "creative": 0}

        standard_set = standard_words_broadcast.value
        standard_count = sum(1 for word in words_list if word in standard_set)
        creative_count = len(words_list) - standard_count

        return {"standard": standard_count, "creative": creative_count}

    # UDF to extract standard count
    def get_standard_count(words_list):
        if not words_list:
            return 0
        standard_set = standard_words_broadcast.value
        return sum(1 for word in words_list if word in standard_set)

    # UDF to extract creative count
    def get_creative_count(words_list):
        if not words_list:
            return 0
        standard_set = standard_words_broadcast.value
        return len(words_list) - sum(1 for word in words_list if word in standard_set)

    standard_udf = F.udf(get_standard_count, IntegerType())
    creative_udf = F.udf(get_creative_count, IntegerType())

    # Apply categorization
    df = df.withColumn("standard_vulgar_count", standard_udf(F.col("vulgar_words_list")))
    df = df.withColumn("creative_vulgar_count", creative_udf(F.col("vulgar_words_list")))

    # Aggregate by city
    creativity_stats = df.groupBy("city").agg(
        F.sum("standard_vulgar_count").alias("total_standard"),
        F.sum("creative_vulgar_count").alias("total_creative"),
        F.sum("vulgar_count").alias("total_vulgar")
    )

    # Calculate percentages
    creativity_stats = creativity_stats.withColumn(
        "standard_percentage",
        (F.col("total_standard") / F.col("total_vulgar")) * 100
    )
    creativity_stats = creativity_stats.withColumn(
        "creative_percentage",
        (F.col("total_creative") / F.col("total_vulgar")) * 100
    )

    # Calculate creativity ratio
    creativity_stats = creativity_stats.withColumn(
        "creativity_ratio",
        F.col("total_creative") / F.col("total_standard")
    )

    logger.info("Creative vs standard analysis complete")
    return creativity_stats, standard_words

# ============================================================================
# VISUALIZATION AND SAVING
# ============================================================================

def create_visualizations(engagement_stats, city_engagement, subreddit_stats,
                         diversity_index, creativity_stats):
    """Create comprehensive visualizations for all analyses"""
    logger.info("Creating visualizations...")

    os.makedirs("output", exist_ok=True)

    # Convert to pandas
    engagement_pd = engagement_stats.toPandas()
    city_engagement_pd = city_engagement.toPandas()
    subreddit_pd = subreddit_stats.toPandas()
    diversity_pd = diversity_index.toPandas()
    creativity_pd = creativity_stats.toPandas()

    # Set style
    plt.style.use('seaborn-v0_8-darkgrid')
    colors = ['#E63946', '#F77F00', '#FCBF49', '#06A77D', '#457B9D']

    # -------------------------
    # 1. ENGAGEMENT CORRELATION
    # -------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Overall engagement by vulgarity level
    category_order = ['none', 'low', 'medium', 'high']
    engagement_pd['vulgarity_category'] = pd.Categorical(
        engagement_pd['vulgarity_category'],
        categories=category_order,
        ordered=True
    )
    engagement_pd = engagement_pd.sort_values('vulgarity_category')

    ax1.bar(engagement_pd['vulgarity_category'], engagement_pd['avg_score'],
            color=colors[0], alpha=0.8)
    ax1.set_xlabel('Vulgarity Level', fontweight='bold', fontsize=11)
    ax1.set_ylabel('Average Score', fontweight='bold', fontsize=11)
    ax1.set_title('Post Score vs Vulgarity Level', fontweight='bold', fontsize=13)
    ax1.grid(axis='y', alpha=0.3)

    # By city
    city_pivot = city_engagement_pd.pivot(index='city', columns='vulgarity_category',
                                          values='avg_score')
    city_pivot = city_pivot[category_order]  # Reorder columns
    city_pivot.plot(kind='bar', ax=ax2, color=colors[:4], alpha=0.8)
    ax2.set_xlabel('City', fontweight='bold', fontsize=11)
    ax2.set_ylabel('Average Score', fontweight='bold', fontsize=11)
    ax2.set_title('Post Score vs Vulgarity Level by City', fontweight='bold', fontsize=13)
    ax2.legend(title='Vulgarity Level', loc='upper right')
    ax2.grid(axis='y', alpha=0.3)
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig("output/engagement_correlation.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved engagement correlation plot")

    # -------------------------
    # 2. SUBREDDIT RANKINGS
    # -------------------------
    fig, axes = plt.subplots(1, 5, figsize=(20, 6))

    cities = sorted(subreddit_pd['city'].unique())
    for idx, city in enumerate(cities):
        city_data = subreddit_pd[subreddit_pd['city'] == city].nsmallest(3, 'rank')
        city_data = city_data.sort_values('vulgarity_rate', ascending=True)

        ax = axes[idx]
        bars = ax.barh(city_data['subreddit'], city_data['vulgarity_rate'],
                      color=colors[idx], alpha=0.8)
        ax.set_xlabel('Vulgarity Rate (%)', fontweight='bold', fontsize=10)
        ax.set_title(f'{city.title()}', fontweight='bold', fontsize=12, pad=10)
        ax.grid(axis='x', alpha=0.3)

        # Add value labels
        for bar in bars:
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{width:.2f}%',
                   ha='left', va='center', fontsize=9, fontweight='bold')

    plt.suptitle('Top 3 Most Vulgar Subreddits by City',
                fontweight='bold', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig("output/top_subreddits_by_city.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved subreddit rankings plot")

    # -------------------------
    # 3. DIVERSITY INDEX
    # -------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    diversity_pd = diversity_pd.sort_values('shannon_diversity_index', ascending=True)

    # Shannon diversity
    ax1.barh(diversity_pd['city'], diversity_pd['shannon_diversity_index'],
            color=colors[2], alpha=0.8)
    ax1.set_xlabel('Shannon Diversity Index', fontweight='bold', fontsize=11)
    ax1.set_ylabel('City', fontweight='bold', fontsize=11)
    ax1.set_title('Vulgar Word Diversity by City', fontweight='bold', fontsize=13)
    ax1.grid(axis='x', alpha=0.3)

    # Unique words
    diversity_pd = diversity_pd.sort_values('unique_vulgar_words', ascending=True)
    ax2.barh(diversity_pd['city'], diversity_pd['unique_vulgar_words'],
            color=colors[3], alpha=0.8)
    ax2.set_xlabel('Unique Vulgar Words', fontweight='bold', fontsize=11)
    ax2.set_ylabel('City', fontweight='bold', fontsize=11)
    ax2.set_title('Unique Vulgar Words Used by City', fontweight='bold', fontsize=13)
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig("output/diversity_index.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved diversity index plot")

    # -------------------------
    # 4. CREATIVE VS STANDARD
    # -------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Stacked bar chart
    creativity_pd = creativity_pd.sort_values('creativity_ratio', ascending=True)
    x = np.arange(len(creativity_pd))

    ax1.barh(creativity_pd['city'], creativity_pd['standard_percentage'],
            label='Standard', color=colors[0], alpha=0.8)
    ax1.barh(creativity_pd['city'], creativity_pd['creative_percentage'],
            left=creativity_pd['standard_percentage'],
            label='Creative', color=colors[1], alpha=0.8)
    ax1.set_xlabel('Percentage of Total Vulgarity', fontweight='bold', fontsize=11)
    ax1.set_ylabel('City', fontweight='bold', fontsize=11)
    ax1.set_title('Standard vs Creative Vulgarity Distribution',
                 fontweight='bold', fontsize=13)
    ax1.legend(loc='upper right')
    ax1.grid(axis='x', alpha=0.3)

    # Creativity ratio
    creativity_pd = creativity_pd.sort_values('creativity_ratio', ascending=True)
    ax2.barh(creativity_pd['city'], creativity_pd['creativity_ratio'],
            color=colors[4], alpha=0.8)
    ax2.set_xlabel('Creativity Ratio (Creative/Standard)', fontweight='bold', fontsize=11)
    ax2.set_ylabel('City', fontweight='bold', fontsize=11)
    ax2.set_title('Vulgar Language Creativity Ratio by City',
                 fontweight='bold', fontsize=13)
    ax2.axvline(x=1.0, color='red', linestyle='--', alpha=0.5, label='Equal (1.0)')
    ax2.legend()
    ax2.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig("output/creative_vs_standard.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved creative vs standard plot")

def save_results(engagement_stats, city_engagement, type_engagement,
                subreddit_stats, diversity_index, creativity_stats, standard_words):
    """Save all results to CSV files"""
    logger.info("Saving results to CSV files...")

    os.makedirs("output", exist_ok=True)

    # Convert to pandas and save
    engagement_stats.toPandas().to_csv("output/engagement_overall.csv", index=False)
    city_engagement.toPandas().to_csv("output/engagement_by_city.csv", index=False)
    type_engagement.toPandas().to_csv("output/engagement_by_type.csv", index=False)

    subreddit_stats.orderBy("city", "rank").toPandas().to_csv(
        "output/subreddit_rankings.csv", index=False
    )

    diversity_index.orderBy(F.desc("shannon_diversity_index")).toPandas().to_csv(
        "output/diversity_index.csv", index=False
    )

    creativity_stats.orderBy(F.desc("creativity_ratio")).toPandas().to_csv(
        "output/creative_vs_standard.csv", index=False
    )

    # Save standard words list
    with open("output/standard_vulgar_words.txt", 'w') as f:
        f.write("Top 15 Most Common Vulgar Words (Standard Profanity):\n")
        f.write("=" * 50 + "\n")
        for i, word in enumerate(standard_words, 1):
            f.write(f"{i}. {word}\n")

    logger.info("All results saved to output/ directory")

    # Print summary
    print("\n" + "="*80)
    print("DEEP DIVE VULGARITY ANALYSIS - SUMMARY")
    print("="*80)

    print("\n1. ENGAGEMENT CORRELATION:")
    print("-" * 40)
    print(engagement_stats.toPandas().to_string(index=False))

    print("\n2. TOP 5 MOST VULGAR SUBREDDITS (Overall, normalized by posts/words):")
    print("-" * 40)
    top_subreddits = subreddit_stats.orderBy(F.desc("vulgarity_rate")).limit(5).toPandas()
    for _, row in top_subreddits.iterrows():
        print(f"  r/{row['subreddit']} ({row['city']})")
        print(f"     Vulgarity rate: {row['vulgarity_rate']:.2f}%")
        print(f"     Vulgar words per 100 posts: {row['vulgar_words_per_100_posts']:.2f}")
        print(f"     Posts analyzed: {int(row['total_posts']):,}")

    print("\n3. DIVERSITY INDEX:")
    print("-" * 40)
    print(diversity_index.orderBy(F.desc("shannon_diversity_index")).toPandas().to_string(index=False))

    print("\n4. CREATIVE VS STANDARD VULGARITY:")
    print("-" * 40)
    print(creativity_stats.orderBy(F.desc("creativity_ratio")).toPandas().to_string(index=False))

    print("\n" + "="*80)
    print("Files saved:")
    print("  - output/engagement_overall.csv")
    print("  - output/engagement_by_city.csv")
    print("  - output/engagement_by_type.csv")
    print("  - output/subreddit_rankings.csv")
    print("  - output/diversity_index.csv")
    print("  - output/creative_vs_standard.csv")
    print("  - output/standard_vulgar_words.txt")
    print("\nVisualizations:")
    print("  - output/engagement_correlation.png")
    print("  - output/top_subreddits_by_city.png")
    print("  - output/diversity_index.png")
    print("  - output/creative_vs_standard.png")
    print("="*80)

def main():
    """Main function"""
    logger.info("Starting Deep Dive Vulgarity Analysis")
    print("="*80)
    print("DEEP DIVE VULGARITY ANALYSIS")
    print("Multiple advanced analyses on vulgar language patterns")
    print("="*80)

    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    logger.info(f"Using Spark master URL: {master_url}")
    print(f"\nConnecting to Spark: {master_url}\n")

    spark = None

    try:
        # Create Spark session
        spark = create_spark_session(master_url)

        # Read and combine data
        comments_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/comments/"
        submissions_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"

        print(f"Reading data from S3...\n")
        combined_df = combine_comments_and_submissions(spark, comments_file, submissions_file)

        print("Adding city tags...")
        df_cities = add_city_tag(combined_df)

        print("Applying NLP pipeline...")
        df_processed = apply_nlp_pipeline(df_cities)

        print("Counting vulgar words...")
        df_vulgar = count_vulgar_words(df_processed)

        # Run all analyses
        print("\n" + "="*80)
        print("Running Analysis 1: Engagement Correlation...")
        engagement_stats, city_engagement, type_engagement = analyze_engagement_correlation(df_vulgar)

        print("Running Analysis 2: Subreddit-Level Rankings...")
        subreddit_stats = analyze_subreddit_vulgarity(df_vulgar)

        print("Running Analysis 3: Diversity Index...")
        diversity_index, word_counts = calculate_diversity_index(df_vulgar)

        print("Running Analysis 4: Creative vs Standard Vulgarity...")
        creativity_stats, standard_words = analyze_creative_vs_standard(df_vulgar, word_counts)

        print("\nCreating visualizations...")
        create_visualizations(engagement_stats, city_engagement, subreddit_stats,
                            diversity_index, creativity_stats)

        print("Saving results...")
        save_results(engagement_stats, city_engagement, type_engagement,
                    subreddit_stats, diversity_index, creativity_stats, standard_words)

        print("\n" + "="*80)
        print("ANALYSIS COMPLETE!")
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
