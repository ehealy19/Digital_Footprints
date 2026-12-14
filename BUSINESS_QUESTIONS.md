# City Subreddit Analysis

## Question 1: How popular is a particular subreddit in terms of unique users?
### Analysis Type: EDA
### Technical Approach:
- For the comments data, group by each of our city subreddits
- Then, for each take the author variable for each comment
- Group by the week of the comment
- Find the unique number of commenters by removing the repeat users
- Find the number of unique commenters per week for each week in the dataset
- Average the per week number over the course of the year
- With the average number of unique commenters per week per subreddit, create a plot (bar chart) that shows the average number for each subreddit in order to compare popularity based on commenters

## Question 2: How does sentiment change for posts regarding sports for each city based on how poor the cities’ NBA team is performing?
### Analysis Type: NLP
### Technical Approach:
- Preprocess text data (tokenization, stop word removal, lemmatization) using Spark NLP
- Filter the data for posts about basketball specifically using keywords
- Apply a pretrained sentiment analysis model (VADER, RoBERTa) to assign sentiment labels or scores to each post
- Group results by city and week to find average sentiment score per city per week and the percentage of positive, negative, and neutral comments
- Download the external NBA dataset (https://www.basketball-reference.com/leagues/NBA_2024_games-october.html)
    - Group by the team that the player is on
    - Using the game ID compare the points scored for each team to determine the winning team
    - Create a column that indicates a Win/Loss for each game
    - Group by week to determine the team’s weekly record for each week of the season
- Plot the average weekly sentiment score for each city and overlay the team’s weekly record to analyze how sentiment changes based on NBA performance


## Question 3: What time of day do people post the most?
### Analysis Type: EDA
### Technical Approach:
- Take the submissions data and group by the subreddit for each individual city
- Use the created_utc variable to extract the hour of the day that the post was made and group by the hour 
- Convert the UTC time stamps to the correct time zones based on the location of city that the subreddit corresponds to
- Count the number of unique submissions made during each hour
- Create time series plot that depicts the number of posts per hour of the day for each of the individual city subreddits

## Question 4: Which city uses the most vulgar language?
### Analysis Type: NLP
### Technical Approach:
- Preprocess text data (tokenization, stop word removal, lemmatization) using Spark NLP
- Import a vulgar word lexicon from open source profanity lists
    - https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/blob/master/en
    - https://www.cs.cmu.edu/~biglou/resources/bad-words.txt
- Flag and count instances where tokens match words in the profanity lexicon
- Use groupBy(city) in Spark to count the total comments and vulgar word occurrences 
- Compute vulgarity rate = (number of vulgar words) / (total number of words or comments) per city
- Rank cities by vulgarity rate and visualize results
- Expected outcome: Identify which city’s online community exhibits the highest proportion of vulgar language, offering insights into regional variation in online tone or communication style.

## Question 5: Which words indicate the distinct dialect for each city?
### Analysis Type: NLP
### Technical Approach:
- Preprocess text data (tokenization, stop word removal, lemmatization) using Spark NLP
- Compute word frequency distributions per city using Spark’s groupBy and count
- Calculate TF-IDF or log-odds ratios to identify words that are statistically distinctive to each city compared to all others
- Rank words by distinctiveness per city and review manually or cross-reference with known regional slang dictionaries.
- Use clustering or PCA on word-embedding vectors (Word2Vec, fastText) to see if cities group by linguistic similarity
- Use heatmaps to show how certain slang terms or phrases are distributed geographically
- Expected outcome: Identify signature words, slang, or expressions that characterize each city’s online dialect to reveal how local identity and culture are reflected in language use

## Question 6: Can we predict post score (upvotes - downvotes) based on content keywords and city characteristics?
### Analysis Type: ML
### Technical Approach:
- Engineer features: TF-IDF vectors from post titles/text, post length, time of day, day of week, city identifiers
- Train regression models (Linear Regression, Random Forest Regressor, Gradient-Boosted Trees) to predict post score (one model for all cities, with features about the city as inputs)
- Evaluate with RMSE, MAE, and R² metrics; group predictions by city and compare metrics to see if certain cities do better
- Get feature importance from tree-based models to identify which keywords/topics have high scores in each city
- Compare model performance across cities and regions (Northeast, South, Midwest, West) to find geographic patterns
- Expected outcome: finding which topics are popular with each city's community, possibly showing what gets more approval/disapproval between cities

## Question 7: Which kind of posts get the most engagement?
### Analysis Type: EDA
### Technical Approach:
- Utilize the dataset including all city subreddits
- Extract the score variable which indicates the number of upvotes minus the number of downvotes on the post
- Take the top 10% of posts in terms of score
- Match the post to a pre-specified topic using simple text processing (lowercasing, removing stopwords) and a Regex-based function
- Count the number of posts in the top 10% belonging to each topic category
- Create a bar chart or pie chart that shows the number of proportion of high scoring posts across topics categories

## Question 8: What are the most talked about topics in each city?
### Analysis Type: NLP
### Technical Approach:
- Tokenize text using Spark NLP and generate term frequencies or word embeddings to represent content
- Apply LDA, k-means clustering, or BERTopic to identify underlying themes in each city
- For each city, determine the top n topics 
- Compare topic distributions across cities to identify shared vs. unique conversation themes
- Create word clouds or a bar chart to display top topics by city
- Expected outcome: Discover which themes (e.g., local politics, housing, sports, nightlife) dominate discussions in each city, revealing geographic differences in online interests and concerns.

## Question 9: Can we create an average posting for each city using a character-based RNN?
### Analysis Type: ML
### Technical Approach:
- Normalize the reddit data (remove punctuations, special characters, convert to lowercase, remove whitespace)
- Filter the subreddits and group by each city:
- For each city:
    - Define the training, validation, and test splits of the data using DataLoader
    - Define the RNN model
    - Write a training loop that uses the RNN model
    - Write an evaluation function to hyperparamter tune the model
    - Write a text generation function using the trained and tuned RNN model
    - Prompt the model to write an average posting

## Question 10: Can we predict which food-related posts will receive high engagement based on cuisine type, city, and content features?
### Analysis Type: ML
### Technical Approach:
- Filter food focused posts and extract cuisine categories (Italian, Mexican, Asian, BBQ, etc.) using keyword matching
- Engineer features: TF-IDF vectors from post text, cuisine type, city, post length, time of day posted
- Train binary classification models (Random Forest/Gradient Boosted Trees) to predict high engagement (one model for all cities)
- Evaluate with precision, recall, F1-score, and AUC-ROC
- Compare feature importance between different cities to identify which cuisines drive engagement differently by region
- Expected outcome: Identify cuisine preferences and content patterns that predict popular food discussions, showing if local culinary preferences change engagement between city subreddits and pick out popular cuisines/foods in each city



## Summary
- EDA Questions: 1, 3, 7 (3 questions)
- NLP Questions: 2, 4, 5, 8 (4 questions) 
- ML Questions: 6, 9, 10 (3 questions)
