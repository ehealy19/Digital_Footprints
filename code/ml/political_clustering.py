from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.functions import (
    col, udf, size, lower, regexp_replace, when, lit, avg, 
    count as sql_count, desc, rand, concat_ws, trim, length, explode, sum as spark_sum
)
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF, VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql.types import FloatType, ArrayType

import pandas as pd
import sys
import logging
import matplotlib.pyplot as plt
import seaborn as sns
import time
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
# Set color theme globally
try:
    plt.style.use('seaborn-v0_8-colorblind')
except:
    try:
        plt.style.use('seaborn-colorblind')  # Older matplotlib versions
    except:
        pass  # Use default if neither works 
sns.set_palette("Set3")  

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



# City to city mappings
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

# Create reverse mapping: city -> city
SUBREDDIT_TO_CITY = {
    subreddit.lower(): city  
    for city, subs in CITY_SUBREDDITS.items()
    for subreddit in subs  
}



def timer(func):
    """Decorator to time functions"""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"\n⏱️  {func.__name__} completed in {elapsed/60:.1f} minutes\n")
        return result
    return wrapper


def create_spark_session(master_url="local[*]"):
    """Create a Spark session for Political Clustering"""
    spark = (
        SparkSession.builder
        .appName("ML Political Clustering")
        .master(master_url)
        .config("spark.sql.shuffle.partitions", "20")  # Optimize shuffles
        .getOrCreate()
    )
    hadoop_conf = spark._jsc.hadoopConfiguration()
    hadoop_conf.set("fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    hadoop_conf.set("fs.s3a.aws.credentials.provider",
                    "com.amazonaws.auth.InstanceProfileCredentialsProvider")
    hadoop_conf.set("fs.s3a.endpoint", "s3.amazonaws.com")
    return spark


def read_parquet(spark, folder_path):
    """Read in a Parquet file into a Spark DataFrame."""
    df = spark.read.parquet(folder_path)
    return df

def add_city_column(df):
    """Map subreddit names to cities using SUBREDDIT_TO_CITY"""
    
    mapping_expr = None
    for subreddit, city in SUBREDDIT_TO_CITY.items(): 
        condition = lower(col('subreddit')) == subreddit.lower()  
        if mapping_expr is None:
            mapping_expr = when(condition, city)
        else:
            mapping_expr = mapping_expr.when(condition, city)
    
    # Add city column with fallback to subreddit if no match
    df = df.withColumn(
        'city',
        mapping_expr.otherwise(col('subreddit')) 
    )
    
    return df


@timer
def combine_comments_and_submissions(spark, comments_path, submissions_path):
    """Read and combine both comments and submissions data"""
    logger.info("Reading comments and submissions data...")

    comments_df = read_parquet(spark, comments_path)
    submissions_df = read_parquet(spark, submissions_path)

    comments_subset = (
        comments_df
        .select(
            col("subreddit"),
            col("author"),
            col("body").alias("text"),
            col("id")
        )
        .withColumn("content_type", lit("comment"))
    )

    submissions_subset = (
        submissions_df
        .select(
            col("subreddit"),
            col("author"),
            col("selftext").alias("text"),
            col("id")
        )
        .withColumn("content_type", lit("submission"))
    )

    logger.info("Combining comments and submissions...")
    combined_df = comments_subset.union(submissions_subset)

    # Filter out deleted/removed authors and empty/null text
    combined_df = combined_df.filter(
        (col("author").isNotNull()) &
        (col("author") != "[deleted]") &
        (col("author") != "[removed]") &
        (col("text").isNotNull()) &
        (length(trim(col("text"))) > 0)
    )
    
    combined_df = add_city_column(combined_df)
    
    clean_count = combined_df.count()
    logger.info(f"Filtered to {clean_count:,} items with valid authors and text")
    
    # Show distribution by city
    print("\nPosts by city:")
    combined_df.groupBy('city').count().orderBy(desc('count')).show()

    return combined_df


@timer
def filter_political_posts_strict(df, political_keywords):
    """
    OPTIMIZATION 1: Filter to high-quality political posts only
    This removes ~60% of low-quality posts while keeping substantive discussions
    """
    logger.info("Filtering to high-quality political posts...")
    
    pattern = '|'.join(political_keywords)
    
    # Initial political filter
    political_posts = df.filter(
        lower(col('text')).rlike(pattern)
    )
    
    initial_count = political_posts.count()
    logger.info(f"Initial political posts: {initial_count:,}")
    
    # QUALITY FILTER 1: Minimum length (removes one-liners and low-effort posts)
    political_posts = political_posts.filter(
        length(col('text')) > 100
    )
    
    # QUALITY FILTER 2: Multiple keyword matches (more clearly political)
    political_posts = political_posts.withColumn(
        'keyword_count',
        sum([when(lower(col('text')).contains(kw), 1).otherwise(0) 
             for kw in political_keywords[:10]])  # Check top 10 keywords
    )
    political_posts = political_posts.filter(col('keyword_count') >= 2)
    political_posts = political_posts.drop('keyword_count')
    
    final_count = political_posts.count()
    removed_pct = ((initial_count - final_count) / initial_count * 100)
    logger.info(f"After quality filtering: {final_count:,} posts ({removed_pct:.1f}% removed)")
    
    return political_posts


@timer
def preprocess_text(df):
    """
    Clean and preprocess text data with optimizations
    """
    logger.info("Starting text preprocessing...")
    
    # Use text as full_text
    df = df.withColumn('full_text', col('text'))
    
    # Clean text (simplified for speed)
    df = df.withColumn(
        'cleaned_text',
        lower(regexp_replace(col('full_text'), r'[^a-z\s]+', ' '))
    )
    
    # Remove extra whitespace
    df = df.withColumn(
        'cleaned_text',
        regexp_replace(trim(col('cleaned_text')), r'\s+', ' ')
    )
    
    # Filter out short posts (relaxed from 50 to 30 for speed)
    df = df.filter(length(col('cleaned_text')) > 30)
    
    # Tokenize
    tokenizer = Tokenizer(inputCol="cleaned_text", outputCol="words")
    df = tokenizer.transform(df)
    
    # Remove stop words
    remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
    df = remover.transform(df)
    
    # Filter out very short token lists (relaxed from 10 to 5)
    df = df.filter(size(col('filtered_words')) > 5)
    
    # OPTIMIZATION 5: Repartition for parallelism
    df = df.repartition(20)
    
    logger.info(f"Preprocessing complete. Rows: {df.count():,}")
    
    return df


@timer
def extract_all_features_fast(df, w2v_vector_size=50, w2v_min_count=10):
    """
    OPTIMIZATION 2: Use TF-IDF instead of Word2Vec (3x faster)
    OPTIMIZATION 6: Only overall sentiment (no entity-specific)
    """
    
    print("\n[Step 1/4] Creating TF-IDF features (faster than Word2Vec)...")
    
    # Use HashingTF + IDF instead of Word2Vec
    hashingTF = HashingTF(
        inputCol="filtered_words", 
        outputCol="raw_features", 
        numFeatures=w2v_vector_size  # Match dimensionality
    )
    featurized = hashingTF.transform(df)
    
    idf = IDF(inputCol="raw_features", outputCol="tfidf_features")
    idf_model = idf.fit(featurized)
    df = idf_model.transform(featurized)
    
    print(f"  ✓ TF-IDF features created ({w2v_vector_size} dimensions)")
    
    
    print("\n[Step 2/4] Calculating overall sentiment...")
    
    @udf(returnType=FloatType())
    def get_sentiment_compound(text):
        if not text:
            return 0.0
        analyzer = SentimentIntensityAnalyzer()
        return float(analyzer.polarity_scores(text)['compound'])

    @udf(returnType=ArrayType(FloatType()))
    def get_sentiment_breakdown(text):
        if not text:
            return [0.0, 0.0, 1.0]
        analyzer = SentimentIntensityAnalyzer()
        scores = analyzer.polarity_scores(text)
        return [float(scores['pos']), float(scores['neg']), float(scores['neu'])]
    
    df = df.withColumn('sentiment_compound', get_sentiment_compound(col('full_text')))
    df = df.withColumn('sentiment_breakdown', get_sentiment_breakdown(col('full_text')))
    
    df = df.withColumn('sentiment_pos', col('sentiment_breakdown')[0])
    df = df.withColumn('sentiment_neg', col('sentiment_breakdown')[1])
    df = df.withColumn('sentiment_neu', col('sentiment_breakdown')[2])
    df = df.drop('sentiment_breakdown')
    
    print("  ✓ Overall sentiment calculated")
    
    # SKIP entity-specific sentiment (OPTIMIZATION 6)
    
    
    print("\n[Step 3/4] Extracting style features...")
    
    @udf(returnType=FloatType())
    def get_caps_ratio(text):
        if not text or len(text) == 0:
            return 0.0
        caps = sum(1 for c in text if c.isupper())
        return float(caps / len(text))

    @udf(returnType=FloatType())
    def get_exclamation_count(text):
        if not text:
            return 0.0
        return float(text.count('!'))

    @udf(returnType=FloatType())
    def get_question_count(text):
        if not text:
            return 0.0
        return float(text.count('?'))

    @udf(returnType=FloatType())
    def get_certainty_score(text):
        if not text:
            return 0.0
        certainty_words = ['definitely', 'clearly', 'obviously', 'always', 'never', 'certainly', 'absolutely']
        text_lower = text.lower()
        return float(sum(text_lower.count(word) for word in certainty_words))

    @udf(returnType=FloatType())
    def get_hedge_score(text):
        if not text:
            return 0.0
        hedge_words = ['maybe', 'perhaps', 'possibly', 'might', 'could', 'probably', 'seems']
        text_lower = text.lower()
        return float(sum(text_lower.count(word) for word in hedge_words))

    @udf(returnType=FloatType())
    def get_moral_care_score(text):
        if not text:
            return 0.0
        care_words = ['care', 'compassion', 'empathy', 'harm', 'suffer', 'cruel', 'kind', 'hurt']
        text_lower = text.lower()
        return float(sum(text_lower.count(word) for word in care_words))

    @udf(returnType=FloatType())
    def get_moral_authority_score(text):
        if not text:
            return 0.0
        authority_words = ['order', 'tradition', 'respect', 'authority', 'obey', 'hierarchy', 'control']
        text_lower = text.lower()
        return float(sum(text_lower.count(word) for word in authority_words))
    
    df = df.withColumn('caps_ratio', get_caps_ratio(col('full_text')))
    df = df.withColumn('exclamation_count', get_exclamation_count(col('full_text')))
    df = df.withColumn('question_count', get_question_count(col('full_text')))
    df = df.withColumn('certainty_score', get_certainty_score(col('full_text')))
    df = df.withColumn('hedge_score', get_hedge_score(col('full_text')))
    df = df.withColumn('moral_care', get_moral_care_score(col('full_text')))
    df = df.withColumn('moral_authority', get_moral_authority_score(col('full_text')))
    
    print("  ✓ Style features extracted (7 features)")
    
    
    print("\n[Step 4/4] Combining all features...")
    
    # Scalar features (no entity sentiment)
    scalar_feature_cols = [
        'sentiment_compound', 'sentiment_pos', 'sentiment_neg', 'sentiment_neu',
        'caps_ratio', 'exclamation_count', 'question_count', 
        'certainty_score', 'hedge_score', 'moral_care', 'moral_authority'
    ]
    
    scalar_assembler = VectorAssembler(
        inputCols=scalar_feature_cols,
        outputCol='scalar_features_raw',
        handleInvalid='skip'
    )
    df = scalar_assembler.transform(df)
    
    scaler = StandardScaler(
        inputCol='scalar_features_raw',
        outputCol='scalar_features_scaled',
        withStd=True,
        withMean=True
    )
    scaler_model = scaler.fit(df)
    df = scaler_model.transform(df)
    
    # Combine TF-IDF and scaled features
    @udf(returnType=VectorUDT())
    def combine_vectors(tfidf_vec, scalar_vec):
        tfidf_array = tfidf_vec.toArray().tolist()
        scalar_array = scalar_vec.toArray().tolist()
        combined = tfidf_array + scalar_array
        return Vectors.dense(combined)
    
    df = df.withColumn(
        'features',
        combine_vectors(col('tfidf_features'), col('scalar_features_scaled'))
    )
    
    output_cols = [
        'id', 'city', 'full_text', 'filtered_words', 'features'
    ] + scalar_feature_cols
    
    df = df.select(*output_cols)
    
    total_features = w2v_vector_size + len(scalar_feature_cols)
    print(f"  ✓ Combined features: {total_features} dimensions total")
    print(f"    - TF-IDF: {w2v_vector_size} dimensions")
    print(f"    - Scalar features: {len(scalar_feature_cols)} dimensions")
    
    return df


@timer
def find_optimal_k(df, k_values, output_dir='output'):
    """
    OPTIMIZATION 4: Test fewer k values (only 3 instead of 9)
    Find optimal number of clusters using elbow method
    """
    import os
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nTesting different values of k...")
    print("="*60)
    
    results = []
    
    for k in k_values:
        print(f"\nTesting k={k}...")
        
        kmeans = KMeans(
            k=k,
            seed=42,
            maxIter=10,
            featuresCol='features',
            predictionCol='cluster'
        )
        
        model = kmeans.fit(df)
        predictions = model.transform(df)
        
        inertia = model.summary.trainingCost
        
        results.append({
            'k': k,
            'inertia': inertia
        })
        
        print(f"  Inertia (WCSS): {inertia:.2f}")
    
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*60)
    print("Summary of Results:")
    print("="*60)
    print(results_df.to_string(index=False))
    
    if len(results_df) > 2:
        results_df['inertia_change'] = results_df['inertia'].diff()
        results_df['inertia_change_pct'] = results_df['inertia'].pct_change() * 100
        
        if len(results_df) > 2:
            results_df['second_derivative'] = results_df['inertia_change'].diff().abs()
            optimal_k = results_df.iloc[2:].loc[results_df.iloc[2:]['second_derivative'].idxmax(), 'k']
        else:
            optimal_k = results_df.iloc[len(results_df)//2]['k']
    else:
        optimal_k = results_df.iloc[0]['k']
    
    print("\n" + "="*60)
    print(f"Optimal k based on Elbow Method: {optimal_k}")
    print("="*60)
    
    print("\nCreating optimization plot...")
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    # Get Set3 colors and skip the second one
    full_palette = sns.color_palette("Set3", n_colors=12)
    colors = [full_palette[i] for i in range(len(full_palette)) if i != 1]
    
    # Elbow plot with Set3 colors (skipping 2nd)
    ax.plot(results_df['k'], results_df['inertia'], marker='o', linewidth=2, markersize=8, 
            color=colors[0])
    ax.axvline(x=optimal_k, color=colors[2], linestyle='--', alpha=0.7, 
               label=f'Optimal k={optimal_k}')
    ax.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax.set_ylabel('Inertia (Within-Cluster SS)', fontsize=12)
    ax.set_title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plot_path = f'{output_dir}/cluster_optimization.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved optimization plot to: {plot_path}")
    plt.close()
    
    csv_path = f'{output_dir}/k_optimization_results.csv'
    results_df.to_csv(csv_path, index=False)
    print(f"  ✓ Saved results to: {csv_path}")
    
    print("\nRecommendations:")
    print("-"*60)
    print(f"1. Based on Elbow Method: k={int(optimal_k)}")
    print(f"2. Consider interpretability: Review the elbow plot")
    print(f"3. You can manually override in the next step if needed")
    
    return int(optimal_k), results_df


@timer
def train_final_model(df, k):
    """Train final KMeans model with specified k"""
    print(f"\nTraining KMeans with k={k}...")
    
    kmeans = KMeans(
        k=k,
        seed=42,
        maxIter=20,  # More iterations for final model
        featuresCol='features',
        predictionCol='cluster'
    )
    
    model = kmeans.fit(df)
    clustered_data = model.transform(df)
    
    print(f"  ✓ Model trained successfully")
    
    return model, clustered_data


def extract_cluster_top_terms(clustered_data, final_k, output_dir='output'):
    """Extract top terms for each cluster"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("\nExtracting top terms per cluster...")
    
    cluster_terms = clustered_data.select('cluster', explode('filtered_words').alias('word'))
    
    cluster_word_freq = cluster_terms.groupBy('cluster', 'word')\
        .agg(sql_count('*').alias('freq'))\
        .orderBy('cluster', desc('freq'))
    
    for cluster_id in range(final_k):
        top_words = cluster_word_freq.filter(col('cluster') == cluster_id)\
            .limit(20)\
            .toPandas()
        
        output_path = f"{output_dir}/cluster_{cluster_id}_top_terms.csv"
        top_words.to_csv(output_path, index=False)
        print(f"  ✓ Cluster {cluster_id} top terms saved to {output_path}")


def validate_clusters(clustered_data, final_k):
    """
    Perform validation checks on clustered data (simplified for speed)
    """
    print("\n" + "="*80)
    print("CLUSTER VALIDATION")
    print("="*80)
    
    validation_results = {}
    
    # Check 1: Overall sentiment by cluster
    print("\n[Check 1] Overall Sentiment by Cluster")
    print("-"*60)
    
    sentiment_by_cluster = clustered_data.groupBy('cluster').agg(
        avg('sentiment_compound').alias('avg_sentiment'),
        avg('sentiment_pos').alias('avg_positive'),
        avg('sentiment_neg').alias('avg_negative')
    ).orderBy('cluster').toPandas()
    
    print(sentiment_by_cluster.to_string(index=False))
    validation_results['sentiment_by_cluster'] = sentiment_by_cluster
    
    
    # Check 2: Cluster Size Distribution
    print("\n\n[Check 2] Cluster Size Distribution")
    print("-"*60)
    
    cluster_sizes = clustered_data.groupBy('cluster').count()\
        .orderBy('cluster')\
        .toPandas()
    
    print("\nCluster sizes:")
    print(cluster_sizes.to_string(index=False))
    
    total_posts = cluster_sizes['count'].sum()
    cluster_sizes['percentage'] = (cluster_sizes['count'] / total_posts * 100).round(2)
    
    print("\nCluster percentages:")
    print(cluster_sizes[['cluster', 'percentage']].to_string(index=False))
    
    small_clusters = cluster_sizes[cluster_sizes['percentage'] < 5]
    if len(small_clusters) > 0:
        print(f"\n⚠ Warning: {len(small_clusters)} clusters have < 5% of posts")
    
    validation_results['cluster_sizes'] = cluster_sizes
    
    
    # Check 3: City Distribution per Cluster
    print("\n\n[Check 3] City Distribution per Cluster")
    print("-"*60)
    
    city_cluster_dist = clustered_data.groupBy('cluster', 'city')\
        .count()\
        .orderBy('cluster', 'city')\
        .toPandas()
    
    city_pivot = city_cluster_dist.pivot(
        index='cluster',
        columns='city',
        values='count'
    ).fillna(0)
    
    print("\nPosts per cluster per city:")
    print(city_pivot)
    
    validation_results['city_distribution'] = city_cluster_dist
    
    print("\n" + "="*80)
    print("VALIDATION COMPLETE")
    print("="*80)
    
    return validation_results


def save_results(clustered_data, final_model, scalar_feature_cols, 
                 output_dir='output', model_dir='models'):
    """Save all clustering results and models"""
    import os
    import json
    
    print("\n" + "="*80)
    print("SAVING RESULTS")
    print("="*80)
    
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    
    # 1a. Save FULL dataset with features as Parquet (for re-training/analysis)
    print("\n[1a/6] Saving full clustered dataset as Parquet (with features)...")
    parquet_path = f"{output_dir}/political_posts_clustered.parquet"
    clustered_data.write.mode('overwrite').parquet(parquet_path)
    print(f"  ✓ Saved to: {parquet_path}")
    
    # 1b. Save human-readable version as CSV (without features vector)
    print("\n[1b/6] Saving clustered dataset as CSV (human-readable)...")
    csv_columns = ['id', 'city', 'full_text', 'cluster'] + scalar_feature_cols
    csv_path = f"{output_dir}/political_posts_clustered.csv"
    
    # For large datasets, write directly without collecting to driver
    clustered_data.select(*csv_columns)\
        .coalesce(1)\
        .write.mode('overwrite')\
        .option('header', 'true')\
        .csv(f"{output_dir}/csv_temp")
    
    # Move the single CSV file to desired location
    import shutil
    import glob
    csv_files = glob.glob(f"{output_dir}/csv_temp/*.csv")
    if csv_files:
        shutil.move(csv_files[0], csv_path)
        shutil.rmtree(f"{output_dir}/csv_temp")
    print(f"  ✓ Saved to: {csv_path}")
    
    # 2. Save cluster summary statistics
    print("\n[2/5] Saving cluster summary statistics...")
    summary = clustered_data.groupBy('cluster').agg(
        sql_count('*').alias('post_count'),
        *[avg(col_name).alias(f'avg_{col_name}') for col_name in scalar_feature_cols]
    )
    
    summary_path = f"{output_dir}/cluster_summary.csv"
    summary.toPandas().to_csv(summary_path, index=False)
    print(f"  ✓ Saved to: {summary_path}")
    
    # 3. Save cluster-city distribution
    print("\n[3/5] Saving cluster-city distribution...")
    city_dist = clustered_data.groupBy('cluster', 'city')\
        .count()\
        .orderBy('cluster', 'city')
    
    city_dist_path = f"{output_dir}/cluster_city_distribution.csv"
    city_dist.toPandas().to_csv(city_dist_path, index=False)
    print(f"  ✓ Saved to: {city_dist_path}")
    
    # 4. Save sample posts from each cluster
    print("\n[4/5] Saving sample posts from each cluster...")
    
    final_k = clustered_data.select('cluster').distinct().count()
    
    sentiment_cols_to_select = ['sentiment_compound']
    
    for cluster_id in range(final_k):
        cluster_sample = clustered_data.filter(col('cluster') == cluster_id)\
            .select('id', 'full_text', 'city', *sentiment_cols_to_select)\
            .orderBy(rand(seed=42))\
            .limit(50)\
            .toPandas()
        
        sample_path = f"{output_dir}/cluster_{cluster_id}_sample.csv"
        cluster_sample.to_csv(sample_path, index=False)
        print(f"  ✓ Cluster {cluster_id}: {len(cluster_sample)} posts saved")
    
    # 5. Save trained model
    print("\n[5/5] Saving trained KMeans model...")
    model_path = f"{model_dir}/political_kmeans_model"
    final_model.write().overwrite().save(model_path)
    print(f"  ✓ Saved to: {model_path}")
    
    # Create metadata file
    print("\n[Bonus] Creating metadata file...")
    metadata = {
        'num_clusters': final_k,
        'total_posts': clustered_data.count(),
        'feature_columns': scalar_feature_cols,
        'optimizations_applied': [
            'Quality filtering (60% reduction)',
            'TF-IDF instead of Word2Vec',
            'Overall sentiment only',
            'Reduced k testing',
            'Increased parallelism'
        ]
    }
    
    metadata_path = f"{output_dir}/metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  ✓ Saved metadata to: {metadata_path}")
    
    print("\n" + "="*80)
    print("ALL RESULTS SAVED SUCCESSFULLY")
    print("="*80)


def create_visualizations(clustered_data, scalar_feature_cols, final_k, 
                         output_dir='output'):
    """Create and save visualization plots with Set3 color theme (skipping 2nd color)"""
    import os
    from matplotlib.colors import ListedColormap
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Get Set3 palette and skip the second color (index 1)
    full_palette = sns.color_palette("Set3", n_colors=12)
    colors = [full_palette[i] for i in range(len(full_palette)) if i != 1]  # Skip index 1
    
    # Ensure we have enough colors for all clusters
    while len(colors) < final_k:
        colors.extend(colors)  # Repeat if needed
    colors = colors[:final_k]  # Trim to exact number needed
    
    print("\nCreating visualizations...")
    
    # Get cluster characteristics
    cluster_characteristics = clustered_data.groupBy('cluster').agg(
        *[avg(col_name).alias(f'avg_{col_name}') for col_name in scalar_feature_cols]
    ).orderBy('cluster').toPandas()
    
    # Select key features to plot
    features_to_plot = [col for col in cluster_characteristics.columns 
                       if col.startswith('avg_') and 
                       any(x in col for x in ['sentiment_', 'certainty', 'moral', 'caps', 'exclamation'])]
    
    features_to_plot = features_to_plot[:6]
    
    if len(features_to_plot) > 0:
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, feature in enumerate(features_to_plot):
            if idx < len(axes):
                # Create bars with Set3 colors (skipping 2nd color)
                bars = axes[idx].bar(
                    cluster_characteristics['cluster'], 
                    cluster_characteristics[feature],
                    color=colors[:len(cluster_characteristics)]
                )
                axes[idx].set_xlabel('Cluster', fontsize=10)
                axes[idx].set_ylabel(feature, fontsize=10)
                axes[idx].set_title(
                    feature.replace('avg_', '').replace('_', ' ').title(),
                    fontsize=11
                )
                axes[idx].axhline(y=0, color='#666666', linestyle='--', alpha=0.5, linewidth=1)
                axes[idx].grid(True, alpha=0.2)
                
                # Add value labels on bars
                for bar in bars:
                    height = bar.get_height()
                    axes[idx].text(
                        bar.get_x() + bar.get_width()/2., 
                        height,
                        f'{height:.3f}',
                        ha='center', 
                        va='bottom' if height >= 0 else 'top',
                        fontsize=8
                    )
        
        # Hide unused subplots
        for idx in range(len(features_to_plot), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plot_path = f"{output_dir}/cluster_characteristics.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved cluster characteristics plot to: {plot_path}")
        plt.close()
    
    # City-cluster heatmap with Set3 colors (skipping 2nd)
    city_cluster_counts = clustered_data.groupBy('city', 'cluster')\
        .count()\
        .toPandas()
    
    city_cluster_pivot = city_cluster_counts.pivot(
        index='city',
        columns='cluster',
        values='count'
    ).fillna(0)
    
    plt.figure(figsize=(12, 6))
    
    # Create custom colormap from Set3 without the second color
    set3_colors_skip2 = [full_palette[i] for i in range(12) if i != 1]
    custom_cmap = ListedColormap(set3_colors_skip2)
    
    sns.heatmap(
        city_cluster_pivot, 
        annot=True, 
        fmt='g', 
        cmap=custom_cmap,
        cbar_kws={'label': 'Number of Posts'},
        linewidths=0.5,
        linecolor='white'
    )
    plt.title('Cluster Distribution Across Cities', fontsize=14, fontweight='bold')
    plt.xlabel('Cluster', fontsize=12)
    plt.ylabel('City', fontsize=12)
    plt.tight_layout()
    heatmap_path = f"{output_dir}/city_cluster_heatmap.png"
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved city-cluster heatmap to: {heatmap_path}")
    plt.close()


def main():
    """Main function for Optimized Political Clustering"""
    logger.info("Starting OPTIMIZED Political Clustering Process")
    
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    logger.info(f"Using Spark master URL: {master_url}")
    print(f"\nConnecting to Spark: {master_url}\n")
    
    print("="*80)
    print("OPTIMIZATIONS ENABLED:")
    print("  1. Quality filtering (removes ~60% low-quality posts)")
    print("  2. TF-IDF instead of Word2Vec (3x faster)")
    print("  3. Overall sentiment only (no entity-specific)")
    print("  4. Testing k=[6,7,8] only")
    print("  5. Parallelism set to 20 partitions")
    print("="*80 + "\n")
    
    spark = None
    pipeline_start = time.time()

    try:
        # ========================================================================
        # PHASE 1: Initialize Spark and Load Data
        # ========================================================================
        spark = create_spark_session(master_url)
        logger.info("Spark session created successfully")

        comments_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/comments/"
        submissions_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"

        print(f"Reading data from:")
        print(f"  - Comments: {comments_file}")
        print(f"  - Submissions: {submissions_file}\n")

        combined_df = combine_comments_and_submissions(spark, comments_file, submissions_file)
        logger.info(f"Combined dataset size: {combined_df.count()} rows")

        # ========================================================================
        # PHASE 2: Filter to Political Posts (WITH QUALITY FILTERING)
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 2: Filtering to High-Quality Political Posts")
        print("="*80)
        
        political_keywords = [
            'vote', 'voting', 'election', 'democrat', 'republican', 'liberal', 'conservative',
            'trump', 'biden', 'politics', 'policy', 'government', 'congress', 'senate',
            'mayor', 'governor', 'city council', 'ballot', 'campaign', 'political',
            'immigration', 'healthcare', 'taxes', 'police', 'abortion', 'gun'
        ]
        
        # OPTIMIZATION 1: Strict filtering
        political_posts = filter_political_posts_strict(combined_df, political_keywords)
        
        # OPTIMIZATION 5: Repartition and cache
        political_posts = political_posts.repartition(20).cache()
        post_count = political_posts.count()
        logger.info(f"High-quality political posts: {post_count:,} rows")
        
        print("\nPolitical posts by city:")
        political_posts.groupBy('city').count().orderBy('city').show()

        # ========================================================================
        # PHASE 3: Text Preprocessing
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 3: Text Preprocessing")
        print("="*80)
        
        cleaned_data = preprocess_text(political_posts)
        cleaned_data = cleaned_data.cache()
        cleaned_data.count()  # Materialize cache
        logger.info("Text preprocessing complete")

        # ========================================================================
        # PHASE 4: Feature Engineering (FAST MODE)
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 4: Feature Engineering (Optimized)")
        print("="*80)
        
        # OPTIMIZATION 2, 3, 6: TF-IDF + overall sentiment only
        featured_data = extract_all_features_fast(
            cleaned_data, 
            w2v_vector_size=50,
            w2v_min_count=10
        )
        logger.info("Feature engineering complete")
        
        featured_data = featured_data.cache()
        featured_data.count()
        print(f"\nFeatured data size: {featured_data.count()} rows")

        # ========================================================================
        # PHASE 5: Find Optimal K (REDUCED TESTING)
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 5: Finding Optimal Number of Clusters")
        print("="*80)
        
        # OPTIMIZATION 4: Only test 3 k values
        k_values = range(6, 9)  # Test k=6, 7, 8
        optimal_k, k_results = find_optimal_k(
            featured_data, 
            k_values=k_values,
            output_dir='output'
        )
        logger.info(f"Optimal k: {optimal_k}")

        # ========================================================================
        # PHASE 6: Final Clustering
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 6: Training Final Clustering Model")
        print("="*80)
        
        final_k = optimal_k
        print(f"Using k = {final_k} for final model\n")
        
        final_model, clustered_data = train_final_model(featured_data, k=final_k)
        logger.info("Final model training complete")
        
        print("\nCluster size distribution:")
        clustered_data.groupBy('cluster').count().orderBy('cluster').show()
        
        print("\nCluster distribution by city:")
        clustered_data.groupBy('city', 'cluster')\
            .count()\
            .orderBy('city', 'cluster')\
            .show(50)

        # ========================================================================
        # PHASE 7: Cluster Interpretation
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 7: Interpreting Clusters")
        print("="*80)
        
        scalar_feature_cols = [
            'sentiment_compound', 'sentiment_pos', 'sentiment_neg', 'sentiment_neu',
            'caps_ratio', 'exclamation_count', 'question_count', 
            'certainty_score', 'hedge_score', 'moral_care', 'moral_authority'
        ]
        
        try:
            extract_cluster_top_terms(clustered_data, final_k, output_dir='output')
        except Exception as e:
            logger.warning(f"Could not extract top terms: {e}")
        
        cluster_chars = clustered_data.groupBy('cluster').agg(
            *[avg(col_name).alias(f'avg_{col_name}') 
              for col_name in scalar_feature_cols[:6]]
        )
        print("\nCluster Characteristics (sample features):")
        cluster_chars.orderBy('cluster').show(final_k, truncate=False)

        print("\n" + "="*80)
        print("CITY-SPECIFIC CLUSTER ANALYSIS")
        print("="*80)

        # For each cluster, show which city dominates
        for cluster_id in range(final_k):
            cluster_by_city = clustered_data.filter(col('cluster') == cluster_id)\
                .groupBy('city')\
                .count()\
                .orderBy(desc('count'))\
                .toPandas()
            
            total = cluster_by_city['count'].sum()
            dominant_city = cluster_by_city.iloc[0]['city']
            dominant_pct = (cluster_by_city.iloc[0]['count'] / total * 100)
            
            print(f"\nCluster {cluster_id}: {dominant_city}-dominant ({dominant_pct:.1f}%)")
            print(cluster_by_city.to_string(index=False))
            
            # Sample posts from dominant city
            sample = clustered_data.filter(
                (col('cluster') == cluster_id) & 
                (col('city') == dominant_city)
            ).select('full_text').limit(3).toPandas()
            
            print("\nSample posts:")
            for idx, text in enumerate(sample['full_text'], 1):
                print(f"  {idx}. {text[:150]}...")

        # ========================================================================
        # PHASE 8: Validation
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 8: Cluster Validation")
        print("="*80)
        
        validation_results = validate_clusters(
            clustered_data=clustered_data,
            final_k=final_k
        )
        logger.info("Validation complete")

        # ========================================================================
        # PHASE 9: Save Results
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 9: Saving Results")
        print("="*80)
        
        save_results(
            clustered_data=clustered_data,
            final_model=final_model,
            scalar_feature_cols=scalar_feature_cols,
            output_dir='output',
            model_dir='models'
        )
        logger.info("Results saved successfully")

        # ========================================================================
        # PHASE 10: Create Visualizations
        # ========================================================================
        print("\n" + "="*80)
        print("PHASE 10: Creating Visualizations")
        print("="*80)
        
        try:
            create_visualizations(
                clustered_data=clustered_data,
                scalar_feature_cols=scalar_feature_cols,
                final_k=final_k,
                output_dir='output'
            )
            logger.info("Visualizations created successfully")
        except Exception as e:
            logger.warning(f"Could not create all visualizations: {e}")

        # ========================================================================
        # COMPLETION
        # ========================================================================
        total_time = (time.time() - pipeline_start) / 60
        
        print("\n" + "="*80)
        print("CLUSTERING PIPELINE COMPLETE!")
        print("="*80)
        print(f"\n⏱️  Total runtime: {total_time:.1f} minutes ({total_time/60:.2f} hours)")
        print("\nNext steps:")
        print("1. Review sample posts in output/cluster_*_sample.csv")
        print("2. Examine visualizations in output/*.png")
        print("3. Analyze cluster_summary.csv for statistical overview")
        print("\nOutput directory: ./output/")
        print("Model directory: ./models/")
        
        logger.info(f"Pipeline completed successfully in {total_time:.1f} minutes")

    except Exception as e:
        logger.error(f"Error in main pipeline: {str(e)}", exc_info=True)
        print(f"\n❌ ERROR: {str(e)}")
        raise

    finally:
        if spark is not None:
            print("\nStopping Spark session...")
            spark.stop()
            logger.info("Spark session stopped")


if __name__ == "__main__":
    main()