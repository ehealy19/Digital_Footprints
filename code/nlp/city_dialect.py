
import collections
import logging
import os
import re
import sys
from difflib import SequenceMatcher

import nltk

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.ml import Pipeline
from pyspark.ml.feature import StopWordsRemover, Tokenizer
from pyspark.sql import SparkSession
from nltk.sentiment import SentimentIntensityAnalyzer
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, ArrayType, DoubleType
from pyspark.sql.window import Window

matplotlib.use("Agg")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

CSV_DIR = "data/csv/nlp"
PLOTS_DIR = "data/plots"
EXAMPLES_FILE = os.path.join(CSV_DIR, "city_dialect_examples.csv")
DIALECT_TERMS_FILE = os.path.join(CSV_DIR, "dialect_terms.txt")
S3_COMMENT_PATH = "s3a://si408-dsan6000-datasets/project/reddit/parquet/comments/"
S3_SUBMISSION_PATH = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"

CITY_SUBREDDITS = {
    "houston": {
        "houstons", "HoustonSocials", "HoustonFood", "HoustonPlatonicR4R",
        "HoustonClassifieds", "Houstonianr4r", "rockets", "HoustonEvents",
        "Texans", "Houstonphotography", "houstoncirclejerk", "HoustonHistory",
        "AskHouston", "HoustonBeer", "houstonjobs", "HoustonGardening",
        "HoustonGuns", "houstongeeks", "HoustonOutlaws", "PokemonGoHouston",
        "HoustonF1"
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
        "chicago", "CHICubs", "chicagobulls", "hawks", "chicagofood",
        "whitesox", "ChicagoSuburbs", "chicagobeer", "chicagotrees",
        "chicagofire", "AskChicago", "chicagomusicscene", "chicagojobs",
        "chicagohousing", "ChicagoConcerts", "ChicagoList", "chicagoapartments",
        "ChicagoFishing", "CarFreeChicago", "WindyCity"
    }
}

SUBREDDIT_TO_CITY = {
    subreddit.lower(): city
    for city, subreddits in CITY_SUBREDDITS.items()
    for subreddit in subreddits
}

NUM_TARGET_CITIES = len(CITY_SUBREDDITS)

def ensure_directories():
    for path in (CSV_DIR, PLOTS_DIR):
        os.makedirs(path, exist_ok=True)

def load_dialect_terms(file_path=DIALECT_TERMS_FILE):
    if not os.path.exists(file_path):
        logger.warning(f"Dialect terms file not found: {file_path}")
        return []
    
    terms = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            term = line.strip()
            if term:
                terms.append(term.lower())
    
    logger.info(f"Loaded {len(terms)} dialect terms from {file_path}")
    return terms

def create_spark_session(master_url="local[*]") -> SparkSession:
    logger.info("Initializing Spark session")
    spark = (
        SparkSession.builder
        .appName("CityDialectAnalysis")
        .master(master_url)
        .config("spark.executor.memory", "6g")
        .config("spark.driver.memory", "6g")
        .config("spark.executor.cores", "2")
        .config("spark.cores.max", "8")
        .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                "com.amazonaws.auth.InstanceProfileCredentialsProvider")
        .config("spark.hadoop.fs.s3a.endpoint", "s3.amazonaws.com")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .getOrCreate()
    )
    logger.info("Spark session ready")
    return spark

def read_reddit_data(spark: SparkSession):
    logger.info("Reading comments from S3")
    comments_df = spark.read.parquet(S3_COMMENT_PATH).select(
        "id", "subreddit", "author", "body"
    ).withColumn("title", F.lit(None).cast(StringType())) \
     .withColumnRenamed("body", "selftext") \
     .filter(
         (F.col("author").isNotNull()) &
         (F.col("author") != "[deleted]") &
         (F.col("author") != "[removed]") &
         (F.col("selftext").isNotNull()) &
         (F.length(F.trim(F.col("selftext"))) > 0)
     )

    logger.info("Reading submissions from S3")
    submissions_df = spark.read.parquet(S3_SUBMISSION_PATH).select(
        "id", "subreddit", "author", "title", "selftext"
    ).filter(
        (F.col("author").isNotNull()) &
        (F.col("author") != "[deleted]") &
        (F.col("author") != "[removed]") &
        (
            (F.col("selftext").isNotNull() & (F.length(F.trim(F.col("selftext"))) > 0)) |
            (F.col("title").isNotNull() & (F.length(F.trim(F.col("title"))) > 0))
        )
    )

    combined = comments_df.union(submissions_df)
    logger.info("Combined comments and submissions with early filtering")
    return combined

def map_subreddit_to_city(subreddit: str):
    if subreddit:
        return SUBREDDIT_TO_CITY.get(subreddit.lower())
    return None

map_subreddit_to_city_udf = F.udf(map_subreddit_to_city, StringType())

def add_city_column(df):
    df = df.withColumn("city", map_subreddit_to_city_udf(F.col("subreddit")))
    df = df.filter(F.col("city").isNotNull())

    logger.info("Filtered to city-tagged subreddits")
    return df

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def normalize_text_for_matching(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)

    text = re.sub(r'[^a-z\s\'-]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

clean_text_udf = F.udf(clean_text, StringType())
normalize_text_for_matching_udf = F.udf(normalize_text_for_matching, StringType())

def preprocess_text(df):
    df = df.withColumn(
        "raw_text",
        F.concat_ws(
            " ",
            F.coalesce(F.col("title"), F.lit("")),
            F.coalesce(F.col("selftext"), F.lit(""))
        )
    )
    df = df.withColumn("clean_text", clean_text_udf(F.col("raw_text")))

    df = df.withColumn("normalized_text", normalize_text_for_matching_udf(F.col("raw_text")))
    df = df.filter(F.length(F.col("clean_text")) > 10)
    logger.info("Text cleaned and ready for tokenization")
    return df

def tokenize(df):
    tokenizer = Tokenizer(inputCol="clean_text", outputCol="tokens_raw")
    remover = StopWordsRemover(inputCol="tokens_raw", outputCol="tokens")
    pipeline = Pipeline(stages=[tokenizer, remover])
    model = pipeline.fit(df)
    result = model.transform(df).drop("tokens_raw")
    logger.info("Tokenization pipeline complete")
    return result

def filter_overlapping_words(df):
    logger.info("Filtering out overlapping words across cities...")
    exploded = df.select("city", "id", F.explode(F.col("tokens")).alias("token"))
    exploded = exploded.filter(F.length(F.col("token")) > 1)

    token_city_counts = (
        exploded
        .select("token", "city")
        .distinct()
        .groupBy("token")
        .agg(F.count("*").alias("num_cities"))
    )
    

    city_unique_tokens = token_city_counts.filter(F.col("num_cities") == 1).select("token")
    

    exploded_filtered = exploded.join(city_unique_tokens, on="token")
    

    df_filtered = (
        exploded_filtered
        .groupBy("city", "id")
        .agg(F.collect_list("token").alias("tokens"))
    )
    

    original_cols = [col for col in df.columns if col != "tokens"]
    

    df_result = df.select(*original_cols).join(
        df_filtered.select("id", "tokens"), on="id", how="inner"
    )
    
    logger.info("Filtered out overlapping words - keeping only city-unique tokens")
    return df_result

def compute_term_counts(df, top_n=40):
    exploded = df.select("city", F.explode(F.col("tokens")).alias("token"))
    exploded = exploded.filter(F.length(F.col("token")) > 1)

    term_counts = exploded.groupBy("city", "token").agg(F.count("*").alias("count"))

    token_city_counts = (
        term_counts
        .select("token", "city")
        .distinct()
        .groupBy("token")
        .agg(F.count("*").alias("num_cities"))
    )
    
    city_unique_tokens = token_city_counts.filter(F.col("num_cities") == 1).select("token")
    term_counts = term_counts.join(city_unique_tokens, on="token")
    
    logger.info("Filtered out overlapping words - keeping only city-unique tokens")

    global_counts = term_counts.groupBy("token").agg(F.sum("count").alias("global_count"))
    city_totals = term_counts.groupBy("city").agg(F.sum("count").alias("city_total"))

    term_counts = (
        term_counts
        .join(global_counts, on="token")
        .join(city_totals, on="city")
    )
    doc_counts = (
        term_counts
        .select("token", "city")
        .distinct()
        .groupBy("token")
        .agg(F.count("*").alias("city_doc_count"))
    )
    term_counts = term_counts.join(doc_counts, on="token")
    window = Window.partitionBy("city").orderBy(F.desc("count"))
    idf_expression = (
        F.log((F.lit(NUM_TARGET_CITIES) + 1) / (F.col("city_doc_count") + 1)) + 1
    )
    term_counts = (
        term_counts
        .withColumn("rank", F.row_number().over(window))
        .withColumn("term_share_of_city", F.col("count") / F.col("city_total"))
        .withColumn("term_share_of_global", F.col("count") / F.col("global_count"))
        .withColumn(
            "city_specific_lift",
            F.when(F.col("term_share_of_global") > 0,
                   F.col("term_share_of_city") / F.col("term_share_of_global"))
             .otherwise(F.lit(0.0))
        )
        .withColumn("term_idf", idf_expression)
        .withColumn("tfidf", F.col("term_share_of_city") * idf_expression)
    )
    

    logger.info("Computed token ranks per city (city-unique only)")
    return term_counts.filter(F.col("rank") <= top_n)

def similarity_ratio(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()

def find_best_dialect_match(token: str, dialect_terms: list, threshold=0.7) -> str:
    if not dialect_terms:
        return None
    best_match = None
    best_score = 0.0
    for term in dialect_terms:

        if token.lower() == term.lower():
            return term

        if token.lower() in term.lower() or term.lower() in token.lower():
            score = min(len(token), len(term)) / max(len(token), len(term))
            if score > best_score:
                best_score = score
                best_match = term

        else:
            score = similarity_ratio(token, term)
            if score > best_score:
                best_score = score
                if score >= threshold:
                    best_match = term
    return best_match if best_score >= threshold else None

def add_dialect_similarity(term_counts_df, dialect_terms):
    if not dialect_terms:
        return term_counts_df.withColumn("similar_dialect_term", F.lit(None).cast(StringType()))
    
    logger.info(f"Checking similarity to {len(dialect_terms)} dialect terms")
    

    pandas_df = term_counts_df.toPandas()
    

    dialect_set = set(term.lower() for term in dialect_terms)
    

    similar_terms = []
    for token in pandas_df["token"]:
        if not token:
            similar_terms.append(None)
            continue

        if token.lower() in dialect_set:
            similar_terms.append(token)
            continue

        match = find_best_dialect_match(token, dialect_terms, threshold=0.7)
        similar_terms.append(match)
    
    pandas_df["similar_dialect_term"] = similar_terms
    

    spark = term_counts_df.sparkSession
    result_df = spark.createDataFrame(pandas_df)
    
    logger.info(f"Found {sum(1 for x in similar_terms if x is not None)} tokens similar to dialect terms")
    
    return result_df

def save_csv_files(term_counts_df, ngram_results=None, dialect_analysis_df=None):
    ensure_directories()
    term_counts_df.toPandas().to_csv(
        os.path.join(CSV_DIR, "city_dialect_top_tokens.csv"), index=False
    )
    logger.info("Saved CSV outputs")

def plot_heatmap(term_counts_df):
    ensure_directories()
    pandas_df = term_counts_df.filter(F.col("rank") <= 15).toPandas()
    pivot = pandas_df.pivot(
        index="token", columns="city", values="count"
    ).fillna(0)

    plt.figure(figsize=(12, max(6, pivot.shape[0] * 0.4)))
    sns.heatmap(
        pivot,
        cmap="YlGnBu",
        cbar_kws={"label": "Word Frequency"},
        linewidths=0.5,
        fmt='g'
    )
    plt.title("Top City-Unique Words by Frequency")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "nlp", "nlp_dialect_heatmap.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=300)
    plt.close()
    logger.info(f"Saved heatmap to {path}")

def plot_top_tokens_by_city(term_counts_df, top_n=15):
    ensure_directories()
    pandas_df = term_counts_df.filter(F.col("rank") <= top_n).toPandas()
    
    cities = pandas_df["city"].unique()
    n_cities = len(cities)
    fig, axes = plt.subplots(1, n_cities, figsize=(5 * n_cities, 8))
    
    if n_cities == 1:
        axes = [axes]
    
    for idx, city in enumerate(cities):
        city_data = pandas_df[pandas_df["city"] == city].sort_values("count", ascending=True)
        ax = axes[idx]
        
        ax.barh(city_data["token"], city_data["count"], color=f"C{idx}")
        ax.set_xlabel("Word Frequency", fontweight='bold', fontsize=11)
        ax.set_title(f"Top {top_n} City-Unique Words: {city.title()}", fontweight='bold', fontsize=12)
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "nlp", "city_dialect_top_tokens_by_city.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved top tokens by city chart to {path}")

def plot_dialect_term_matches(term_counts_df):
    ensure_directories()
    pandas_df = term_counts_df.toPandas()
    

    matched = pandas_df[pandas_df["similar_dialect_term"].notna()]
    
    if matched.empty:
        logger.warning("No tokens matched dialect terms")
        return
    

    city_matches = matched.groupby("city").size().reset_index(name="count")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    

    city_matches = city_matches.sort_values("count", ascending=True)
    ax1.barh(city_matches["city"], city_matches["count"], color='steelblue')
    ax1.set_xlabel("Number of Matched Tokens", fontweight='bold', fontsize=11)
    ax1.set_title("Dialect Term Matches by City", fontweight='bold', fontsize=13)
    ax1.grid(axis='x', alpha=0.3)
    

    top_matches = matched.groupby(["city", "similar_dialect_term"]).size().reset_index(name="count")
    top_matches = top_matches.sort_values("count", ascending=False).head(20)
    top_matches["label"] = top_matches["city"] + ": " + top_matches["similar_dialect_term"]
    
    ax2.barh(range(len(top_matches)), top_matches["count"], color='coral')
    ax2.set_yticks(range(len(top_matches)))
    ax2.set_yticklabels(top_matches["label"], fontsize=9)
    ax2.set_xlabel("Count", fontweight='bold', fontsize=11)
    ax2.set_title("Top 20 Dialect Term Matches", fontweight='bold', fontsize=13)
    ax2.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "nlp", "city_dialect_term_matches.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved dialect term matches chart to {path}")

def plot_tfidf_heatmap(term_counts_df, top_n=15):
    ensure_directories()
    pandas_df = term_counts_df.filter(F.col("rank") <= top_n).toPandas()
    pivot = pandas_df.pivot(
        index="token", columns="city", values="tfidf"
    ).fillna(0)

    plt.figure(figsize=(12, max(6, pivot.shape[0] * 0.4)))
    sns.heatmap(
        pivot,
        cmap="YlOrRd",
        cbar_kws={"label": "TF-IDF Score"},
        linewidths=0.5,
        fmt='.3f'
    )
    plt.title("Top City-Unique Words by TF-IDF Score")
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "nlp", "city_dialect_tfidf_heatmap.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=300)
    plt.close()
    logger.info(f"Saved TF-IDF heatmap to {path}")

def plot_tfidf_by_city(term_counts_df, top_n=15):
    ensure_directories()
    pandas_df = term_counts_df.filter(F.col("rank") <= top_n).toPandas()
    
    cities = pandas_df["city"].unique()
    n_cities = len(cities)
    fig, axes = plt.subplots(1, n_cities, figsize=(5 * n_cities, 8))
    
    if n_cities == 1:
        axes = [axes]
    
    for idx, city in enumerate(cities):
        city_data = pandas_df[pandas_df["city"] == city].sort_values("tfidf", ascending=True)
        ax = axes[idx]
        
        ax.barh(city_data["token"], city_data["tfidf"], color=f"C{idx}")
        ax.set_xlabel("TF-IDF Score", fontweight='bold', fontsize=11)
        ax.set_title(f"Top {top_n} Words by TF-IDF: {city.title()}", fontweight='bold', fontsize=12)
        ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "nlp", "city_dialect_tfidf_by_city.png")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Saved TF-IDF by city chart to {path}")

def get_sentiment_analyzer():
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        return SentimentIntensityAnalyzer()

def match_dialect_terms(df, dialect_terms):
    if not dialect_terms:
        logger.warning("No dialect terms provided, skipping dialect matching")
        return None
    
    logger.info(f"Matching {len(dialect_terms)} dialect terms in text data")
    

    def find_matching_terms(text: str) -> list:
        if not text:
            return []
        matches = []
        for term in dialect_terms:
            if ' ' not in term:
                pattern = r'\b' + re.escape(term) + r'\b'
            else:
                pattern = re.escape(term)
            if re.search(pattern, text, re.IGNORECASE):
                matches.append(term)
        return matches
    
    find_matching_terms_udf = F.udf(find_matching_terms, ArrayType(StringType()))
    

    df_with_matches = df.withColumn(
        "matched_dialect_terms",
        find_matching_terms_udf(F.col("normalized_text"))
    )
    

    exploded = df_with_matches.select(
        "city", "subreddit", "id",
        F.explode(F.col("matched_dialect_terms")).alias("dialect_term")
    )
    

    dialect_counts = (
        exploded
        .groupBy("city", "dialect_term")
        .agg(
            F.count("*").alias("occurrence_count"),
            F.countDistinct("id").alias("document_count"),
            F.countDistinct("subreddit").alias("subreddit_count")
        )
    )
    
    logger.info("Dialect term matching complete")
    return dialect_counts

def analyze_dialect_term_usage(dialect_counts_df, dialect_terms):
    if dialect_counts_df is None:
        return None
    

    city_totals = (
        dialect_counts_df
        .groupBy("city")
        .agg(F.sum("occurrence_count").alias("total_dialect_occurrences"))
    )
    

    term_totals = (
        dialect_counts_df
        .groupBy("dialect_term")
        .agg(F.sum("occurrence_count").alias("total_occurrences"))
    )
    

    dialect_analysis = (
        dialect_counts_df
        .join(city_totals, on="city")
        .join(term_totals, on="dialect_term")
        .withColumn(
            "city_share",
            F.col("occurrence_count") / F.col("total_dialect_occurrences")
        )
        .withColumn(
            "term_share",
            F.col("occurrence_count") / F.col("total_occurrences")
        )
    )
    

    window = Window.partitionBy("city").orderBy(F.desc("occurrence_count"))
    dialect_analysis = dialect_analysis.withColumn("rank_in_city", F.row_number().over(window))
    

    term_window = Window.partitionBy("dialect_term").orderBy(F.desc("occurrence_count"))
    dialect_analysis = dialect_analysis.withColumn("rank_for_term", F.row_number().over(term_window))
    
    logger.info("Dialect term analysis complete")
    return dialect_analysis

def generate_dialect_examples(tokenized_df, term_counts_df, samples_per_city=3):
    ensure_directories()
    analyzer = get_sentiment_analyzer()
    window = Window.partitionBy("city").orderBy(F.desc("tfidf"))
    top_tokens = (
        term_counts_df.withColumn("tfidf_rank", F.row_number().over(window))
        .filter(F.col("tfidf_rank") <= 12)
        .select("city", "token")
        .collect()
    )

    tokens_by_city = collections.defaultdict(list)
    for row in top_tokens:
        tokens_by_city[row["city"]].append(row["token"])

    examples = []
    for city, tokens in tokens_by_city.items():
        city_df = tokenized_df.filter(F.col("city") == city)
        collected = 0
        seen_tokens = set()
        for token in tokens:
            if token in seen_tokens:
                continue
            sample_rows = (
                city_df.filter(F.array_contains(F.col("tokens"), token))
                .select("clean_text")
                .limit(1)
                .collect()
            )
            if not sample_rows:
                continue
            sample_text = sample_rows[0]["clean_text"]
            sentiment = analyzer.polarity_scores(sample_text)["compound"]
            examples.append(
                {
                    "city": city,
                    "seed_token": token,
                    "sample_text": sample_text,
                    "sentiment_compound": sentiment,
                }
            )
            seen_tokens.add(token)
            collected += 1
            if collected >= samples_per_city:
                break

    if examples:
        pd.DataFrame(examples).to_csv(EXAMPLES_FILE, index=False)
        logger.info("Saved dialect example snippets to %s", EXAMPLES_FILE)
    else:
        logger.warning("No dialect snippets were captured for any city")

def main():
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    logger.info(f"Starting dialect analysis with master {master_url}")
    spark = None
    try:
        spark = create_spark_session(master_url)
        raw_df = read_reddit_data(spark)
        raw_df = add_city_column(raw_df)
        processed = preprocess_text(raw_df)

        processed.cache()
        logger.info("Cached processed dataframe")
        

        tokenized = tokenize(processed)
        tokenized.cache()
        logger.info("Step 1 complete: Tokenized and removed stop words - cached")

        term_counts = compute_term_counts(tokenized, top_n=40)
        term_counts.cache()
        logger.info("Cached term_counts to avoid recomputation")
        
        save_csv_files(term_counts, None, None)
        
        plot_heatmap(term_counts)
        plot_top_tokens_by_city(term_counts, top_n=15)
        plot_tfidf_heatmap(term_counts, top_n=15)
        plot_tfidf_by_city(term_counts, top_n=15)
        generate_dialect_examples(tokenized, term_counts)

        logger.info("Dialect analysis complete")
        

        processed.unpersist()
        tokenized.unpersist()
        term_counts.unpersist()
        logger.info("Cleared cached dataframes")
    except Exception as exc:
        logger.exception(exc)
        return 1
    finally:
        if spark:
            spark.stop()
    return 0

if __name__ == "__main__":
    sys.exit(main())

