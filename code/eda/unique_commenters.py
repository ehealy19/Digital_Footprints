"""
Question 1: How popular is a particular subreddit in terms of unique users?
Analysis Type: EDA

This script analyzes Reddit comment data to determine subreddit popularity
based on unique weekly commenters across 5 city subreddits, normalized by city population.

Technical Approach:
- Group comments by city subreddit
- Extract week from created_utc timestamp
- Calculate unique commenters per week (removing repeat users)
- Average unique commenters over the year
- Normalize by city population for per-capita comparison
- Generate 3 visualizations

Dataset: Reddit City Subreddits Comments (2023-06-01 to 2024-07-31)
"""

import os
import sys
import time
import logging
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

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
        "rockets", "HoustonEvents", "Texans", "Houstonphotography", "houstoncirclejerk", 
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
    subreddit: city
    for city, subs in CITY_SUBREDDITS.items()
    for subreddit in subs
}


def create_spark_session(master_url="local[*]"):
    """Create a Spark session for unique commenters analysis."""
    logger.info("Creating Spark session")
    
    spark = (
        SparkSession.builder
        .appName("UniqueCommentersAnalysis")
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
        
        # Performance settings
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")

        # Serialization
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")

        # Arrow optimization
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")

        .getOrCreate()
    )
    
    logger.info("Spark session created successfully")
    return spark


def add_city_mapping(df):
    """
    Add a 'city' column to the DataFrame by mapping subreddit names to their cities.
    """
    logger.info("Adding city mapping to comments")
    
    # Create Spark mapping expression
    def dict_to_spark_map(d):
        pairs = []
        for k, v in d.items():
            pairs.extend([F.lit(k), F.lit(v)])
        return F.create_map(*pairs)
    
    mapping_expr = dict_to_spark_map(SUBREDDIT_TO_CITY)
    
    df_with_city = df.withColumn(
        "city",
        F.coalesce(mapping_expr.getItem(F.col("subreddit")), F.lit("other"))
    )
    
    # Filter out any 'other' cities
    df_with_city = df_with_city.filter(F.col("city") != "other")
    
    logger.info("City mapping complete")
    return df_with_city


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
    
    This gives us a complete picture of unique users who engage with the subreddit
    either by posting original content (submissions) or participating in discussions (comments).
    
    Returns:
        Spark DataFrame with combined data containing: subreddit, author, created_utc
    """
    logger.info("Reading comments and submissions data...")
    
    # Read both datasets
    comments_df = read_parquet(spark, comments_path)
    submissions_df = read_parquet(spark, submissions_path)
    
    # Select only the columns we need from each dataset
    # Both have: subreddit, author, created_utc
    comments_subset = comments_df.select("subreddit", "author", "created_utc")
    submissions_subset = submissions_df.select("subreddit", "author", "created_utc")
    
    # Union them together
    logger.info("Combining comments and submissions...")
    combined_df = comments_subset.union(submissions_subset)
    
    total_combined = combined_df.count()
    logger.info(f"Combined dataset contains {total_combined:,} total interactions (comments + submissions)")
    
    return combined_df


def process_weekly_unique_commenters(df):
    """
    Process combined data to calculate weekly unique users per CITY.
    Aggregates all subreddits belonging to the same city.
    Counts users who either commented OR posted submissions.
    
    Steps:
    1. Add city mapping to each subreddit
    2. Convert created_utc to date and extract week
    3. Group by city and week
    4. Count unique authors (users) per week
    5. Calculate average unique users per week for each city
    
    Returns:
        Spark DataFrame with weekly stats and Pandas DataFrame with aggregates
    """
    logger.info("Starting weekly unique users processing (by city, comments + submissions)")
    
    # Add city mapping
    df = add_city_mapping(df)
    
    # Filter out deleted/removed authors
    df_clean = df.filter(
        (F.col("author").isNotNull()) & 
        (F.col("author") != "[deleted]") & 
        (F.col("author") != "[removed]")
    )
    
    clean_count = df_clean.count()
    logger.info(f"Filtered to {clean_count:,} interactions with valid authors")
    
    # Convert Unix timestamp to date and extract week/month
    df_with_date = df_clean.withColumn(
        "interaction_date", 
        F.from_unixtime(F.col("created_utc")).cast("date")
    ).withColumn(
        "year", 
        F.year(F.col("interaction_date"))
    ).withColumn(
        "month", 
        F.month(F.col("interaction_date"))
    ).withColumn(
        "week", 
        F.weekofyear(F.col("interaction_date"))
    ).withColumn(
        "year_week",
        F.concat(F.col("year"), F.lit("-W"), F.lpad(F.col("week"), 2, "0"))
    ).withColumn(
        "year_month",
        F.date_format(F.col("interaction_date"), "yyyy-MM")
    )
    
    logger.info("Calculating unique users per city per week")
    
    # Group by CITY and week, count unique authors
    # Use first() to pick one year_month value per year_week to avoid duplicates
    weekly_unique = (
        df_with_date
        .groupBy("city", "year_week")
        .agg(
            F.countDistinct("author").alias("unique_users"),
            F.first("year_month").alias("year_month")
        )
        .orderBy("city", "year_week")
    )
    
    # Calculate average unique users per week for each city
    avg_weekly_unique = (
        weekly_unique
        .groupBy("city")
        .agg(
            F.avg("unique_users").alias("avg_weekly_unique_users"),
            F.count("year_week").alias("num_weeks"),
            F.sum("unique_users").alias("total_weekly_users")
        )
        .orderBy(F.desc("avg_weekly_unique_users"))
    )
    
    logger.info("Weekly aggregation complete")
    
    # Also calculate total unique users across entire dataset per city
    logger.info("Calculating total unique users per city (entire dataset)")
    total_unique = (
        df_clean
        .groupBy("city")
        .agg(F.countDistinct("author").alias("total_unique_users"))
        .orderBy(F.desc("total_unique_users"))
    )
    
    return weekly_unique, avg_weekly_unique, total_unique


def normalize_by_population(avg_df, total_df):
    """
    Add population-normalized metrics to the dataframes.
    Calculates unique users per 100,000 population.
    Now works with 'city' column instead of 'subreddit'.
    """
    logger.info("Normalizing metrics by city population")
    
    # Add population column
    avg_df['population'] = avg_df['city'].map(CITY_POPULATIONS)
    total_df['population'] = total_df['city'].map(CITY_POPULATIONS)
    
    # Calculate per 100k population metrics
    avg_df['avg_weekly_per_100k'] = (avg_df['avg_weekly_unique_users'] / avg_df['population']) * 100000
    total_df['total_unique_per_100k'] = (total_df['total_unique_users'] / total_df['population']) * 100000
    
    # Sort by normalized metrics
    avg_df = avg_df.sort_values('avg_weekly_per_100k', ascending=False)
    total_df = total_df.sort_values('total_unique_per_100k', ascending=False)
    
    logger.info("Population normalization complete")
    
    return avg_df, total_df


def save_dataframes_to_csv(weekly_df, avg_df, total_df, output_dir="output"):
    """Save Spark DataFrames to CSV files for analysis."""
    logger.info(f"Saving DataFrames to CSV in {output_dir}/")
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert to Pandas and save
    weekly_pandas = weekly_df.toPandas()
    avg_pandas = avg_df.toPandas()
    total_pandas = total_df.toPandas()
    
    # Normalize by population
    avg_pandas, total_pandas = normalize_by_population(avg_pandas, total_pandas)
    
    weekly_pandas.to_csv(f"{output_dir}/weekly_unique_users.csv", index=False)
    avg_pandas.to_csv(f"{output_dir}/avg_weekly_unique_users.csv", index=False)
    total_pandas.to_csv(f"{output_dir}/total_unique_users.csv", index=False)
    
    logger.info("CSV files saved successfully")
    
    return weekly_pandas, avg_pandas, total_pandas


def plot_total_unique_normalized_bar(total_df, output_dir="output"):
    """
    Create horizontal bar chart showing TOTAL unique users per 100k population.
    This shows the reach/audience size of each city's subreddit community.
    Includes both people who post AND people who comment.
    """
    logger.info("Creating total unique users normalized bar chart")
    
    # Sort by normalized metric
    total_df_sorted = total_df.sort_values("total_unique_per_100k", ascending=True)
    
    plt.figure(figsize=(10, 8))
    bars = plt.barh(total_df_sorted["city"], total_df_sorted["total_unique_per_100k"], 
                    color='coral', edgecolor='black')
    
    plt.xlabel("Total Unique Active Users\n(per 100,000 population)", 
               fontsize=12, fontweight='bold')
    plt.ylabel("City", fontsize=12, fontweight='bold')
    plt.title("Subreddit Reach: Total Unique Active Users per Capita\n(Posts + Comments, June 2023 - July 2024)", 
              fontsize=14, fontweight='bold', pad=20)
    
    # Add value labels on bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height()/2, 
                f'{width:.0f}',
                ha='left', va='center', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    output_path = f"{output_dir}/total_unique_per_capita_bar.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Total unique normalized bar chart saved to {output_path}")



def plot_heatmap_readable(weekly_df, output_dir="output"):
    """
    Create heatmap with readable month-year labels on x-axis.
    Shows weekly activity across cities with better temporal labeling.
    NOW NORMALIZED by population (per 100k).
    """
    logger.info("Creating heatmap with readable date labels (normalized)")
    
    # Add population and normalize
    weekly_df['population'] = weekly_df['city'].map(CITY_POPULATIONS)
    weekly_df['unique_users_per_100k'] = (weekly_df['unique_users'] / weekly_df['population']) * 100000
    
    # Create a date column for proper sorting
    weekly_df['date'] = pd.to_datetime(weekly_df['year_week'] + '-1', format='%Y-W%W-%w')
    weekly_df = weekly_df.sort_values('date')
    
    # Create readable labels: "MMM YY" for month changes, empty otherwise
    weekly_df['readable_label'] = ''
    prev_month = None
    for idx, row in weekly_df.iterrows():
        current_month = row['date'].strftime('%b %y')
        if current_month != prev_month:
            weekly_df.at[idx, 'readable_label'] = current_month
            prev_month = current_month
    
    # Pivot the data using normalized values
    heatmap_data = weekly_df.pivot(index='city', columns='year_week', values='unique_users_per_100k')
    
    # Sort rows by average activity
    heatmap_data['row_mean'] = heatmap_data.mean(axis=1)
    heatmap_data = heatmap_data.sort_values('row_mean', ascending=False)
    heatmap_data = heatmap_data.drop('row_mean', axis=1)
    
    # Get the readable labels in correct order
    label_dict = weekly_df.drop_duplicates('year_week').set_index('year_week')['readable_label'].to_dict()
    x_labels = [label_dict.get(col, '') for col in heatmap_data.columns]
    
    # Create figure (optimized for 5 cities)
    plt.figure(figsize=(20, 6))
    
    # Create heatmap
    ax = sns.heatmap(heatmap_data, cmap='YlOrRd', 
                     cbar_kws={'label': 'Unique Users per 100k'}, 
                     linewidths=0.5, linecolor='lightgray')
    
    plt.title("Weekly Unique Active Users by City (Normalized)\n(Posts + Comments, June 2023 - July 2024)", 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("Month", fontsize=12, fontweight='bold')
    plt.ylabel("City", fontsize=12, fontweight='bold')
    
    # Only show ticks where there are labels (month markers)
    tick_positions = [i for i, label in enumerate(x_labels) if label != '']
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([x_labels[i] for i in tick_positions], rotation=0, ha='center', fontsize=10)
    
    plt.yticks(fontsize=11, rotation=0)
    plt.tight_layout()
    
    output_path = f"{output_dir}/weekly_activity_heatmap.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Heatmap saved to {output_path}")


def plot_distribution_boxplot(weekly_df, output_dir="output"):
    """
    Create box plot showing distribution of weekly unique users (unnormalized).
    Shows raw activity patterns and variability.
    Includes both people who post and people who comment.
    """
    logger.info("Creating box plot: Distribution of Weekly Unique Users")
    
    # Sort cities by median for better visualization
    city_medians = weekly_df.groupby('city')['unique_users'].median().sort_values(ascending=False)
    sorted_cities = city_medians.index.tolist()
    
    plt.figure(figsize=(12, 8))
    
    # Create box plot
    weekly_df['city'] = pd.Categorical(weekly_df['city'], 
                                       categories=sorted_cities, ordered=True)
    weekly_df_sorted = weekly_df.sort_values('city')
    
    box_plot = plt.boxplot(
        [weekly_df_sorted[weekly_df_sorted['city'] == city_name]['unique_users'].values 
         for city_name in sorted_cities],
        labels=sorted_cities,
        patch_artist=True,
        notch=True,
        vert=False
    )
    
    # Color the boxes with gradient
    colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.8, len(box_plot['boxes'])))
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor('black')
    
    plt.xlabel("Unique Active Users per Week", fontsize=12, fontweight='bold')
    plt.ylabel("City", fontsize=12, fontweight='bold')
    plt.title("Distribution of Weekly Unique Active Users by City\n(Raw Activity: Posts + Comments, June 2023 - July 2024)", 
              fontsize=14, fontweight='bold', pad=20)
    plt.grid(axis='x', alpha=0.3, linestyle='--')
    plt.tight_layout()
    
    output_path = f"{output_dir}/weekly_distribution_boxplot.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Box plot saved to {output_path}")


def main():
    """Main function for unique commenters analysis."""
    
    logger.info("Starting Unique Commenters Analysis (Population-Normalized)")
    logger.info("Question 1: How popular is a particular subreddit in terms of unique users?")

    print("UNIQUE COMMENTERS ANALYSIS (POPULATION-NORMALIZED)")
    print("Question 1: How popular is a particular subreddit in terms of unique users?")
    
    # Get master URL from command line
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    logger.info(f"Using Spark master URL: {master_url}")
    print(f"\nConnecting to Spark: {master_url}")
    
    overall_start = time.time()
    spark = None
    
    try:
        # Create Spark session
        spark = create_spark_session(master_url)
        
        # Read and combine both comments and submissions data
        comments_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/comments/"
        submissions_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
        
        print(f"\nReading data from:")
        print(f"  - Comments: {comments_file}")
        print(f"  - Submissions: {submissions_file}")
        
        combined_df = combine_comments_and_submissions(spark, comments_file, submissions_file)
        
        # Process data
        print("\n" + "-" * 80)
        print("Processing weekly unique users (comments + submissions)...")
        print("-" * 80)
        weekly_df, avg_df, total_df = process_weekly_unique_commenters(combined_df)
        
        # Save to CSV
        print("\nSaving data to CSV files (with normalized metrics)...")
        weekly_pandas, avg_pandas, total_pandas = save_dataframes_to_csv(
            weekly_df, avg_df, total_df
        )
        
        # Display summary statistics
        print(f"\nTotal cities analyzed: {len(total_pandas)}")
        print(f"\nRanked by Total Reach (per 100k population):")
        print(total_pandas[['city', 'total_unique_users', 
                         'population', 'total_unique_per_100k']].to_string(index=False))
        
        # Generate 3 visualizations
        print("Generating 3 visualizations...")
        
        plot_total_unique_normalized_bar(total_pandas)
        print("Generated: Total unique users bar chart (normalized by population)")
        
        plot_heatmap_readable(weekly_pandas)
        print("Generated: Weekly activity heatmap (normalized per 100k population)")
        
        plot_distribution_boxplot(weekly_pandas)
        print("Generated: Distribution box plot (raw weekly activity)")

        print("ANALYSIS COMPLETE")

        overall_end = time.time()
        total_time = overall_end - overall_start
        logger.info(f"Analysis completed successfully in {total_time:.2f} seconds")
        
    except Exception as e:
        logger.exception(f"Error occurred during analysis: {str(e)}")
        print(f"\nERROR: Analysis failed")
        print(f"Error message: {str(e)}")
        print("Check logs for more details")
        return 1
        
    finally:
        # Always stop Spark session
        if spark is not None:
            logger.info("Stopping Spark session")
            spark.stop()
            print("\nSpark session stopped.")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())