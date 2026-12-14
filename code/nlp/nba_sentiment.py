"""
Task NLP: Sentiment Analysis based on NBA performance

This script performs sentiment analysis of the subreddit data, determing how sentiment changes weekly
compared to the perfomance of the corresponding NBA team.

Dataset: Reddit City Subreddits Submissions

Preprocesses text data (tokenization, stop word removal, lemmatization) using Spark NLP
Filters the data for posts about basketball specifically using keywords
Applies a pretrained sentiment analysis model (VADER, RoBERTa) to assign sentiment labels or scores to each post
Groups results by city and week to find average sentiment score per city per week and the percentage of positive, negative, and neutral comments
Reads in the external NBA dataset:
    Groups by the team that the player is on
    Using the game ID compares the points scored for each team to determine the winning team
    Creates a column that indicates a Win/Loss for each game
    Groups by week to determine the team’s weekly record for each week of the season
Plots the average weekly sentiment score for each city and overlay the team’s weekly record to analyze how sentiment changes based on NBA performance
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import nltk
nltk.download('vader_lexicon')
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from pyspark.sql.functions import pandas_udf
from pyspark.sql.window import Window


def create_spark_session(master_url="local[*]"):
    """Create a Spark session for NBA Sentiment Analysis NLP"""
    spark = (
        SparkSession.builder
        .appName("SentimentAnalysis")
        .master(master_url)
        .getOrCreate())
    return spark

def read_parquet(spark, folder_path):
    """
    Read in a Parquet file into a Spark DataFrame.
    @param spark: the spark session
    @param folder_path (str): path to reddit data
    return: dataframe of reddit data
    """
    df = spark.read.parquet(folder_path)
    return df

def read_csv(spark, folder_path):
    """
    Read in a CSV file into a Spark DataFrame.
    @param spark: spark session
    @param folder_path (str): path to nba csv data
    return: dataframe of nba data
    """
    df = spark.read.csv(folder_path, header=True, inferSchema=True)
    return df

def filter_basketball(df):
    """
    Filters all the subreddits, keeping only those with mentions of basketball or the NBA
    @param df: dataframe of reddit posts data
    return: df of only basketball related reddit posts
    """
    # defining keywords for basketball mentions
    basketball_keywords = [
        "nba","basketball","lakers","clippers","bulls","rockets","knicks", "nets", "sixers", "76ers", "6ers",
        "demar derozan", "zach lavine", "nikola vucevic", "coby white", "patrick williams",
        "anthony davis", "lebron james", "taurean prince", "austin reaves", "dangelo russell", 
        "robert covington", "paul george", "kawhi leonard", "russell westbrook", "ivica zubac",
        "dillon brooks", "jalen green", "alperen sengun", "jabari smith", "jabari smith jr", "fred vanvleet", 
        "rj barrett", "jalen brunson", "quentin grimes", "julius randle", "mitchell robinson",
        "joel embiid", "embiid", "tobias harris", "tyrese maxey", "deanthony melton", "pj tucker",
        "mikal bridges", "nic claxton", "spencer dinwiddie", "cameron johnson", "ben simmons",
        "mvp", "playoffs", "nba playoffs"
    ]
    # keeping only basketball related posts
    pattern = "|".join(basketball_keywords)
    return df.filter(
        F.col("text").isNotNull() &
        F.lower(F.col("text")).rlike(pattern))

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
    def to_local(ts, city):
        if ts is None or city not in city_timezone_map:
            return None
        utc_dt = pd.to_datetime(ts, unit='s', utc=True)
        return utc_dt.tz_convert(city_timezone_map[city]).date().isoformat()
    udf_local = F.udf(lambda ts, city: to_local(ts, city), StringType())
    df = df.withColumn("local_date", udf_local(F.col("created_utc"), F.col("city")))
    df = df.withColumn("week", F.weekofyear("local_date"))
    return df

# performing sentiment analysis
vader = SentimentIntensityAnalyzer()
@pandas_udf(StringType())
def vader_sentiment_udf(text_series: pd.Series) -> pd.Series:
    """Initializing sentiment analysis using off-the-shelf Vader.
    return: data with -1 for negative, 0 for neutral, and 1 for positive sentiment."""
    results = []
    for t in text_series:
        if t is None:
            results.append("neutral")
            continue
        score = vader.polarity_scores(t)["compound"]
        if score >= 0.05:
            results.append("positive")
        elif score <= -0.05:
            results.append("negative")
        else:
            results.append("neutral")
    return pd.Series(results)

def sent_classification(df, text_col='text'):
    """
    Applying the sentiment to all the posts.
    @param df: dataframe of reddit posts
    @param text_col (str): the column name of post body text
    return: dataframe with sentiment scores
    """
    # apply sentiment classification to posts
    return df.withColumn("sentiment", vader_sentiment_udf(F.col(text_col)))

def nba_data_clean(df):
    """Group by the team that the player is on.
    Using the game ID compare the points scored for each team to determine the winning team
    Create a column that indicates a Win/Loss for each game
    Group by week to determine the team’s weekly record for each week of the season"""
    # renaming columns
    df = df.withColumnRenamed("Visitor/Neutral", "AWAY_TEAM") \
           .withColumnRenamed("PTS3", "AWAY_PTS") \
           .withColumnRenamed("Home/Neutral", "HOME_TEAM") \
           .withColumnRenamed("PTS5", "HOME_PTS") \
           .withColumnRenamed("Date", "GAME_DATE")
    df = df.withColumn("GAME_DATE", F.trim(F.col("GAME_DATE")))
    df = df.withColumn("GAME_DATE", F.to_timestamp("GAME_DATE", "EEE MMM dd yyyy"))

    # defining the winner based on pts and pts against
    df = df.withColumn(
        "WINNER",
        F.when(F.col("HOME_PTS") > F.col("AWAY_PTS"), F.col("HOME_TEAM"))
         .otherwise(F.col("AWAY_TEAM")))

    # creating entries for each team for each game
    home_df = df.select(
        F.col("HOME_TEAM").alias("TEAM_NAME"),
        "GAME_DATE",
        F.weekofyear("GAME_DATE").alias("week"),
        F.when(F.col("HOME_TEAM") == F.col("WINNER"), 1).otherwise(0).alias("win"))
    away_df = df.select(
        F.col("AWAY_TEAM").alias("TEAM_NAME"),
        "GAME_DATE",
        F.weekofyear("GAME_DATE").alias("week"),
        F.when(F.col("AWAY_TEAM") == F.col("WINNER"), 1).otherwise(0).alias("win"))
    combined = home_df.unionByName(away_df)

    # counting the weekly wins for each team
    weekly_wins = combined.groupBy("TEAM_NAME", "week").agg(
        F.sum("win").alias("weekly_wins"))

    # counting the number of games played each week
    weekly_games = combined.groupBy("TEAM_NAME", "week").agg(
        F.count("*").alias("weekly_games"))

    # creating one datasets with weekly games and wins
    weekly = weekly_wins.join(weekly_games, ["TEAM_NAME", "week"])

    # windowing for cumulative wins/sums
    w = Window.partitionBy("TEAM_NAME").orderBy("week") \
              .rowsBetween(Window.unboundedPreceding, Window.currentRow)
    weekly = weekly.withColumn("cum_wins", F.sum("weekly_wins").over(w))
    weekly = weekly.withColumn("cum_games", F.sum("weekly_games").over(w))
    weekly = weekly.withColumn("win_pct", F.col("cum_wins") / F.col("cum_games"))

    return weekly

def reddit_weekly(df):
    """
    Grouping the reddit posts by the week of the year.
    @param df: reddit dataframe
    return: dataframe grouped by week
    """
    # creating weekly blocks of posts
    reddit_df_weekly = df.groupBy("city", "week") \
        .agg(F.avg(
            F.when(F.col("sentiment")=="positive", 1)
            .when(F.col("sentiment")=="negative", -1)
            .otherwise(0)
        ).alias("avg_sentiment"))
    return reddit_df_weekly

def sentiment_plot(reddit_df):
    """
    Creating plot that just shows sentiment of the reddit posts weekly.
    @param reddit_df: dataframe of reddit data w sentiment and weeks
    """
    # creating pandas dataframe to work with, lowering, weekly
    reddit_pd = reddit_df.toPandas()
    reddit_pd["city"] = reddit_pd["city"].str.lower()
    reddit_pd = reddit_pd.sort_values("week")
    # setting specific plot style for this project
    sns.set_style('whitegrid')
    plt.rcParams['figure.figsize'] = (14,7)
    all_cities = reddit_pd['city'].dropna().unique()
    base_colors = plt.cm.Set3(range(12))
    color_indices = [0,2,3,4,5]
    # correct colors for each city
    city_color_map = {city: base_colors[color_indices[i]] for i, city in enumerate(all_cities)}
    # creating pivot table for plotting
    pivot_df = reddit_pd.pivot_table(
        index="week",
        columns="city",
        values="avg_sentiment",
        aggfunc="mean"
    ).reset_index()
    long_df = pivot_df.melt(
        id_vars="week",
        var_name="city",
        value_name="avg_sentiment"
    )
    num_cities = long_df["city"].nunique()
    plt.figure(figsize=(14, 7))
    # creating the line plot
    sns.lineplot(
        data=long_df,
        x='week',
        y='avg_sentiment',
        hue='city',
        linewidth=2.5,
        marker='o',
        palette=city_color_map
    )
    # titles and axes labels
    plt.xlabel("Week")
    plt.ylabel("Average Sentiment")
    plt.title("Average Weekly Sentiment by City", fontsize=18, fontweight="bold")
    plt.legend(title="City", title_fontsize=12)
    plt.tight_layout()
    plt.savefig("overall_sentiment_by_city.png")
    plt.close()

def compare_plot(reddit_df, nba_df):
    """
    Creating a plot with the weekly sentiment and NBA win percentage to compare.
    @param reddit_df: reddit data with sentiment and weeks
    @param nba_df: nba data with win percentage column
    """
    # mapping each city to its NBA team
    TEAM_MAP = {
        "los angeles": "Los Angeles Lakers",
        "new york": "New York Knicks",
        "chicago": "Chicago Bulls",
        "houston": "Houston Rockets",
        "philly": "Philadelphia 76ers"
    }
    # converting to pandas dataframes
    reddit_pd = reddit_df.toPandas()
    nba_pd = nba_df.toPandas()
    reddit_pd["city"] = reddit_pd["city"].str.lower()
    reddit_pd["TEAM_NAME"] = reddit_pd["city"].map(TEAM_MAP)

    # setting theme and size of plot
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14, 8)
    all_cities = reddit_pd['city'].dropna().unique()
    base_colors = plt.cm.Set3(range(12))
    base_colors = plt.cm.Set3(range(12))
    color_indices = [0,2,3,4,5]
    city_color_map = {city: base_colors[color_indices[i]] for i, city in enumerate(all_cities)}
    # setting subplot settings
    fig, axes = plt.subplots(
        nrows=5, ncols=1,
        figsize=(14, 22),
        sharex=True
    )
    city_list = list(TEAM_MAP.keys())
    # plotting each city, but each in a subplot of same plot
    for i, city in enumerate(city_list):
        team_name = TEAM_MAP[city]
        ax = axes[i]
        reddit_city = reddit_pd[reddit_pd["city"] == city]
        merged = reddit_city.merge(
            nba_pd,
            on=["TEAM_NAME", "week"],
            how="left"
        ).sort_values("week")
        # sentiment line
        sns.lineplot(
            data=merged,
            x="week",
            y="avg_sentiment",
            label="Avg Sentiment",
            linewidth=2.5,
            ax=ax,
            color='black',
            marker="o"
        )
        # win percentage line
        sns.lineplot(
            data=merged,
            x="week",
            y="win_pct",
            label="Cumulative Win %",
            linewidth=2.5,
            ax=ax,
            color=city_color_map[city],
            marker="o"
        )
        ax.set_title(f"{team_name}", fontsize=14, fontweight='bold')
        ax.set_ylabel("Value")
        if i == 0:
            ax.legend()
    # title for the entire plot
    axes[-1].set_xlabel("Week")
    fig.suptitle("Reddit Sentiment vs NBA Team Performance (All Teams)", fontsize=18, fontweight='bold')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig("sentiment_vs_winpct_all_teams.png")
    plt.close()

def main():
    """Main function for NLP NBA Sentiment"""
    # stating the Spark session
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    spark = create_spark_session(master_url)
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")
    # reading in reddit and nba data
    posts_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
    nba_data = "./nba_boxscores.csv"

    # working with reddit data
    posts_df = read_parquet(spark, posts_file)
    posts_df = posts_df.withColumn("text", F.concat_ws(" ", "title", "selftext"))
    reddit_df = filter_basketball(posts_df)
    reddit_df_cities = add_city_tag(reddit_df)
    reddit_df_cities_time = convert_to_timezone(reddit_df_cities)
    reddit_df_sent = sent_classification(reddit_df_cities_time, text_col="text")
    reddit_df_final = reddit_weekly(reddit_df_sent)

    # working with NBA data
    nba_df = read_csv(spark, nba_data)
    nba_df_final = nba_data_clean(nba_df)

    # plotting the two
    compare_plot(reddit_df_final, nba_df_final)

    # doing overall sentiment analysis (no basketball)
    reddit_df_cities1 = add_city_tag(posts_df)
    reddit_df_cities_time1 = convert_to_timezone(reddit_df_cities1)
    reddit_df_sent1 = sent_classification(reddit_df_cities_time1, text_col="text")
    reddit_df_final1 = reddit_weekly(reddit_df_sent1)
    sentiment_plot(reddit_df_final1)

    # stopping spark
    spark.stop()

if __name__ == "__main__":
    main()