"""
Task: Most Commonly Used Vulgar Words by City

This script analyzes which specific vulgar words are most frequently used in each city,
providing insights into regional differences in profanity usage patterns.

Dataset: Reddit City Subreddits Comments + Submissions
"""

import sys
import os
import re
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, FloatType, ArrayType, StringType, StructType, StructField
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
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
        .appName("VulgarWordsAnalysisByCity")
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
    """Read and combine both comments and submissions data"""
    logger.info("Reading comments and submissions data...")

    comments_df = read_parquet(spark, comments_path)
    submissions_df = read_parquet(spark, submissions_path)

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

    logger.info("Combining comments and submissions...")
    combined_df = comments_subset.union(submissions_subset)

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
        'tokens'
    )

    logger.info("NLP pipeline applied successfully")
    return result_df

def extract_vulgar_words(df):
    """
    Extract all vulgar words found in each item.
    Returns a DataFrame with individual vulgar word occurrences.
    """
    logger.info("Extracting vulgar words by city...")

    single_words, multi_word_phrases = get_profanity_lexicon()

    # Broadcast both sets to all workers
    spark_context = df.sparkSession.sparkContext
    single_words_broadcast = spark_context.broadcast(single_words)
    phrases_broadcast = spark_context.broadcast(multi_word_phrases)

    # UDF to get all vulgar content found with counts
    def get_vulgar_words_with_counts(tokens, text):
        if tokens is None or text is None:
            return []

        results = []

        # Get single words
        profanity = single_words_broadcast.value
        for token in tokens:
            if token.lower() in profanity:
                results.append(token.lower())

        # Get phrases (count each occurrence)
        text_lower = text.lower()
        phrases = phrases_broadcast.value
        for phrase in phrases:
            count = text_lower.count(phrase)
            for _ in range(count):
                results.append(phrase)

        return results

    # Register UDF
    get_vulgar_words_udf = F.udf(get_vulgar_words_with_counts, ArrayType(StringType()))

    # Apply UDF to get array of vulgar words
    df = df.withColumn("vulgar_words_list", get_vulgar_words_udf(F.col("tokens"), F.col("text")))

    # Filter to only items that contain vulgar words
    df = df.filter(F.size(F.col("vulgar_words_list")) > 0)

    logger.info("Vulgar word extraction complete")
    return df

def analyze_vulgar_words_by_city(df):
    """
    Analyze frequency of specific vulgar words by city.
    Returns a DataFrame with word counts per city.
    """
    logger.info("Analyzing vulgar word frequencies by city...")

    # Explode the array so each vulgar word gets its own row
    df_exploded = df.select(
        "city",
        F.explode("vulgar_words_list").alias("vulgar_word")
    )

    # Count occurrences of each word in each city
    word_counts = df_exploded.groupBy("city", "vulgar_word").agg(
        F.count("*").alias("count")
    )

    # Add rank within each city
    from pyspark.sql.window import Window
    window_spec = Window.partitionBy("city").orderBy(F.desc("count"))
    word_counts = word_counts.withColumn("rank", F.row_number().over(window_spec))

    logger.info("Word frequency analysis complete")
    return word_counts

def create_visualizations(word_counts_df, top_n=15):
    """Create visualizations showing top vulgar words by city"""
    logger.info("Creating visualizations...")

    os.makedirs("output", exist_ok=True)

    # Convert to pandas
    pandas_df = word_counts_df.toPandas()

    # Get unique cities
    cities = pandas_df['city'].unique()

    # Set up color palette
    colors = ['#E63946', '#F77F00', '#FCBF49', '#EAE2B7', '#D62828']

    # Create subplot for each city
    fig, axes = plt.subplots(len(cities), 1, figsize=(12, 4 * len(cities)))
    if len(cities) == 1:
        axes = [axes]

    for idx, city in enumerate(sorted(cities)):
        city_data = pandas_df[pandas_df['city'] == city].nsmallest(top_n, 'rank')
        city_data = city_data.sort_values('count', ascending=True)

        ax = axes[idx]
        bars = ax.barh(city_data['vulgar_word'], city_data['count'],
                       color=colors[idx % len(colors)], alpha=0.8)
        ax.set_xlabel('Frequency', fontweight='bold', fontsize=11)
        ax.set_ylabel('Vulgar Word', fontweight='bold', fontsize=11)
        ax.set_title(f'Top {top_n} Most Common Vulgar Words - {city.title()}',
                    fontweight='bold', fontsize=13, pad=10)
        ax.grid(axis='x', alpha=0.3)

        # Add count labels on bars
        for bar in bars:
            width = bar.get_width()
            ax.text(width, bar.get_y() + bar.get_height()/2,
                   f'{int(width):,}',
                   ha='left', va='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig("output/top_vulgar_words_by_city.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved visualization to output/top_vulgar_words_by_city.png")

    # Create a heatmap showing top words across all cities
    logger.info("Creating comparison heatmap...")

    # Get top 20 overall words
    overall_top_words = (
        pandas_df.groupby('vulgar_word')['count']
        .sum()
        .nlargest(20)
        .index.tolist()
    )

    # Create pivot table
    heatmap_data = pandas_df[pandas_df['vulgar_word'].isin(overall_top_words)]
    pivot_table = heatmap_data.pivot_table(
        values='count',
        index='vulgar_word',
        columns='city',
        fill_value=0
    )

    # Normalize by city to show relative usage
    pivot_normalized = pivot_table.div(pivot_table.sum(axis=0), axis=1) * 100

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(pivot_normalized, annot=True, fmt='.1f', cmap='YlOrRd',
                cbar_kws={'label': 'Percentage of City\'s Total Vulgar Words (%)'})
    plt.title('Relative Usage of Top Vulgar Words by City',
             fontweight='bold', fontsize=14, pad=15)
    plt.xlabel('City', fontweight='bold', fontsize=12)
    plt.ylabel('Vulgar Word', fontweight='bold', fontsize=12)
    plt.tight_layout()
    plt.savefig("output/vulgar_words_heatmap.png", dpi=300, bbox_inches='tight')
    plt.close()
    logger.info("Saved heatmap to output/vulgar_words_heatmap.png")

def save_results(word_counts_df, top_n=50):
    """Save detailed results to CSV files"""
    logger.info("Saving results to CSV...")

    os.makedirs("output", exist_ok=True)
    pandas_df = word_counts_df.toPandas()

    # Save full results
    pandas_df.sort_values(['city', 'rank']).to_csv(
        "output/vulgar_words_by_city_full.csv", index=False
    )
    logger.info("Saved full results to output/vulgar_words_by_city_full.csv")

    # Save top N for each city
    top_by_city = pandas_df[pandas_df['rank'] <= top_n].sort_values(['city', 'rank'])
    top_by_city.to_csv(f"output/vulgar_words_by_city_top{top_n}.csv", index=False)
    logger.info(f"Saved top {top_n} results to output/vulgar_words_by_city_top{top_n}.csv")

    # Print summary
    print("TOP VULGAR WORDS BY CITY")

    for city in sorted(pandas_df['city'].unique()):
        print(f"\n{city.upper()}:")
        print("-" * 40)
        city_top = pandas_df[pandas_df['city'] == city].nsmallest(15, 'rank')
        for _, row in city_top.iterrows():
            print(f"  {row['rank']:2d}. {row['vulgar_word']:20s} - {int(row['count']):,} times")


def main():
    """Main function"""
    logger.info("Starting Vulgar Words by City Analysis")
    print("MOST COMMONLY USED VULGAR WORDS BY CITY")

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

        print("Extracting vulgar words...")
        df_vulgar = extract_vulgar_words(df_processed)

        print("Analyzing word frequencies by city...")
        word_counts = analyze_vulgar_words_by_city(df_vulgar)

        print("Creating visualizations...")
        create_visualizations(word_counts, top_n=15)

        print("Saving results...")
        save_results(word_counts, top_n=50)

        print("ANALYSIS COMPLETE")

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
