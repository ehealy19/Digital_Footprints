"""
Task ML: Post Generation

This script performs trains 5 individual character-based LSTM models from the reddit post data.
The models are hyperparameter trained and then exported for later testing.
The end result is a model that can be prompted to create similar Reddit posting
in the style of the specific city subreddits. 

Dataset: Reddit City Subreddits Posts

**Disclaimer: this code was re-worked from homework 4 from DSAN 6600: Neural Networks.**
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as SF
import pandas as pd
import sys

import re
import torch.nn as nn
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import random
import torch.nn.functional as TF
import platform
import torch
platform.processor()
import matplotlib.pyplot as plt
import seaborn as sns

def create_spark_session(master_url="local[*]"):
    """Create a Spark session for Post Generation"""
    spark = (
        SparkSession.builder
        .appName("ML Generative")
        .master(master_url)
        .getOrCreate()
    )
    hadoop_conf = spark._jsc.hadoopConfiguration()
    hadoop_conf.set("fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
    hadoop_conf.set("fs.s3a.aws.credentials.provider",
                    "com.amazonaws.auth.InstanceProfileCredentialsProvider")
    hadoop_conf.set("fs.s3a.endpoint", "s3.amazonaws.com")
    return spark

def read_parquet(spark, folder_path):
    """
    Read in a Parquet file into a Spark DataFrame.
    @param spark: the spark session
    @param folder_path: path to reddit data
    return: dataframe of reddit data
    """
    # reading the reddit posts
    df = spark.read.parquet(folder_path)
    return df

def clean_text(text):
    """
    Cleaning the text for ML training.
    @param text: a string of reddit text data
    return: one string of all text data
    """
    if text is None:
        return ""
    # removing all non-ascii characters from the text
    text = text.encode('ascii', errors='ignore').decode()
    # putting all text to lowercase
    text = text.lower()
    # replace multiple whitespace with a single space
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def combine(df, text_col="selftext"):
    """
    Cleans all rows individually and then combines into one pandas text.
    @param df: dataframe of reddit data
    @param text_col (str): name of column where reddit body text is
    return: cleaned string of all reddit text
    """
    # clean each of the rows
    clean_udf = SF.udf(clean_text, returnType=SF.StringType())
    df_clean = df.withColumn("selftext", clean_udf(SF.col(text_col)))
    rows = df_clean.select(text_col).dropna().limit(100000).toPandas()['selftext'].tolist()
  
    # combine into one large text corpus
    full_text = " ".join(rows)
    return full_text

def build_encoding(text):
    """
    Helper function that builds a character level vocabulary for ML purposes.
    @param text (str): the combined string of all reddit text
    return the encodings, characters, stoi, itos
    """
    # sorting the characters
    chars = sorted(list(set(text)))
    # geetting the size of the vocabulary
    vocab_size = len(chars)
    print(f"Unique characters: {vocab_size}")
    # stoi and itos and encodings
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    encoded = [stoi[c] for c in text]
    return chars, stoi, itos, encoded

def normalize(df, text_col="selftext"):
    """
    Noramlizing the text by combining into string and building encoding
    @param df: dataframe of reddit data
    @param text_col (str): name of body text column
    return: the combined text string, characters, encodings, itos, and stoi
    """
    text = combine(df, text_col=text_col)
    # build vocabulary + encodings
    chars, stoi, itos, encoded = build_encoding(text)
    # subset for debugging (shorter runs because no GPU)
    print("Original encoded length:", len(encoded))
    encoded = encoded[:100000]
    print("Subset length:", len(encoded))
    return text, chars, stoi, itos, encoded

def filter_by_city(df, city, subreddit_col="subreddit"):
    """
    Filter the data by the city
    @param df: the reddit data
    @param city (str): the city to filter by
    @param subreddit_col (str): name of body text column
    return: the dataframe of reddit data only for one specified city
    """
    # defining the subreddits that belong to each city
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
    # mapping city to subreddit
    subreddit_to_city = {
        subreddit: city_name
        for city_name, subs in CITY_SUBREDDITS.items()
        for subreddit in subs
    }
    def dict_to_spark_map(d: dict):
        pairs = []
        for k, v in d.items():
            pairs.extend([SF.lit(k), SF.lit(v)])
        return SF.create_map(*pairs)
    mapping_expr = dict_to_spark_map(subreddit_to_city)
    # keeping only the specific city and column
    df = df.withColumn(
        "city",
        SF.coalesce(mapping_expr.getItem(SF.col(subreddit_col)), SF.lit("other")))
    # filtering and checking for nulls
    df_filtered = df.filter(SF.lower(SF.col("city")) == SF.lit(city.lower()))
    df_filtered = df_filtered.filter(SF.col("selftext").isNotNull())
    return df_filtered

def splitting_data(encoded):
    """
    Defining the train, validation, and test splits (80% train, 10% val, 10% test)
    @param encoded: the encoded character text
    return: training, validation, and test data
    """
    # defining the splits
    train_len = 0.8
    val_len = 0.1
    n = len(encoded)
    # splitting the encoded data
    train_data = encoded[:int(train_len * n)]
    val_data = encoded[int(train_len * n):int((train_len + val_len) * n)]
    test_data = encoded[int((train_len + val_len) * n):]
    return train_data, val_data, test_data

# class to create the dataset from custom Pytorch Dataset
class create_dataset(Dataset):
    # inherits from Dataset
    def __init__(self, data, seq_length):
        self.data = data # the endoded data (numbers indicating characters)
        self.seq_length = seq_length # the length of each sequence

    def __len__(self):
        return len(self.data) - self.seq_length

    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.seq_length + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long) # input sequence
        y = torch.tensor(chunk[1:], dtype=torch.long) # target sequence (input sequence shifted over one)
        return x, y # return the input and target

def processing(train_data, val_data, test_data):
    """
    Procesisng the training, test, and validation data (datasets, batching)
    @param train_data: training dataset
    @param val_data: validation dataset
    @param test_data: test dataset
    return: training, validation, and test loaders
    """
    # hyperparameters to make the dataset
    seq_length = 100 # 100 character
    batch_size = 64 # 64 sequences each time
    # taking the datasets and making the custom Pytorch datasets
    train_ds = create_dataset(train_data, seq_length)
    val_ds = create_dataset(val_data, seq_length)
    test_ds = create_dataset(test_data, seq_length)
    # batching the datasets using the DataLoader
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    return train_loader, val_loader, test_loader

# defining the RNN (LSTM) model
class CharLSTM(nn.Module): # inherits from nn.Module
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers):
        """
        defines an LSTM for character-level modeling
        @param vocab_size: number of characters in the vocab
        @param embed_size: embedding layer size
        @param hidden_size: hidden layer size
        @param num_layers: number of hidden (LSTM) layers
        """
        super(CharLSTM, self).__init__() # reference to
        self.embedding = nn.Embedding(vocab_size, embed_size) # embedding layers
        self.lstm = nn.LSTM(embed_size, hidden_size, num_layers, batch_first=True) # LSTM layers
        self.fc = nn.Linear(hidden_size, vocab_size) # fully connected (NN) layers

    def forward(self, x, hidden=None):
        """
        Performs the forward pass of the LSTM
        @param x: the sequence of the character indices (integers representing characters)
        @return: output of LSTM (logits) and the hidden state
        """
        x = self.embedding(x) # takes (batch_size, seq_length) and outputs (batch size, seq_length, embed_size)
        output, hidden = self.lstm(x, hidden) # puts the embedded sequence into LSTM layer
        # returns the intermediate states (at each char) and the final hidden state
        logits = self.fc(output) # gets the logits for each embedding (probs after softmax)
        return logits, hidden # (batch_size, seq_length, vocab_size)
    
def train_model(model, train_loader, vocab_size, val_loader=None, epochs=6, lr=0.002):
    """
    Trains to find optimal params; goes through batches of input-output pairs with the forward pass computing loss, backpropping and updating weights
    @param model: the char-level LSTM model
    @param train_loader: DataLoader for the training data (x,y pairs)
    @param vocab_size: number of chars in the vocabulary
    @param epochs: number of training iterations
    @param lr: learning rate
    @return the optimal model and the training losses
    """
    criterion = nn.CrossEntropyLoss() # initating the loss function (CCE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr) # initiating the optimizer
    train_losses = [] # initiating to hold training losses
    val_losses = []
    val_perplexities = []

    for epoch in range(epochs): # iterating through the epochs
        model.train() # training mode for the model
        total_loss = 0 # starting the total training loss at zero

        for x, y in train_loader: # iterating through the batches (mini batch)
            optimizer.zero_grad() # initiating gradients as zero for each step
            logits, _ = model(x) # performing the forward pass to get logits (raw scores)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1)) # computing the loss
            loss.backward() # backpropogation step
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step() # updating the weights
            total_loss += loss.item() # updating the total loss with new loss

        avg_train_loss = total_loss / len(train_loader) # calculating average training loss (need for perplexity)
        train_losses.append(avg_train_loss) # appending this iterations training loss
        print("Epoch: ", epoch+1, "/", epochs, "Train Loss: ", avg_train_loss)

        # collecting validation and perplexity for plotting purposes
        if val_loader is not None:
            model.eval()
            vloss = 0
            with torch.no_grad():
                for x, y in val_loader:
                    logits, _ = model(x)
                    loss = criterion(logits.view(-1, vocab_size), y.view(-1))
                    vloss += loss.item()
            avg_val_loss = vloss / len(val_loader)
            perplexity = torch.exp(torch.tensor(avg_val_loss)).item()
            val_losses.append(avg_val_loss)
            val_perplexities.append(perplexity)
            print(f"  Val Loss: {avg_val_loss:.4f}  Perplexity: {perplexity:.2f}")

    return model, train_losses, val_losses, val_perplexities

def plot_losses(train_losses, val_losses):
    """
    Plots the training and validation losses
    @param train_losses: loss values from training set
    @param val_losses: loss values from validation set
    """
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14,8)
    base_colors = plt.cm.Set3(range(12))
    color_indices = [0,2,3,4,5]
    train_color = base_colors[color_indices[0]]
    val_color   = base_colors[color_indices[1]]
    df = pd.DataFrame({
        "epoch": list(range(1, len(train_losses) + 1)),
        "train_loss": train_losses,
        "val_loss": val_losses
    })
    plt.figure(figsize=(14,8))
    sns.lineplot(data=df, x="epoch", y="train_loss", label="Training Loss", color=train_color)
    sns.lineplot(data=df, x="epoch", y="val_loss", label="Validation Loss", color=val_color)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("train_val_loss.png")
    plt.show()

def plot_perplexity(perplexities, title="Validation Perplexity"):
    """
    Plots the validation perplexity while training
    @param perplexities: validation perplexity values
    @param title (str): title of the plot
    """

    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (14,8)
    base_colors = plt.cm.Set3(range(12))
    color_indices = [0,2,3,4,5]
    perp_color = base_colors[color_indices[2]]
    df = pd.DataFrame({
        "epoch": list(range(1, len(perplexities) + 1)),
        "perplexities": perplexities
    })
    plt.figure(figsize=(14,8))
    sns.lineplot(data=df, x="epoch", y="perplexities", marker='o', label="Perplexity Values", color=perp_color)
    plt.xlabel("Epoch")
    plt.ylabel("Perplexity")
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("val_perplexity.png")
    plt.show()

def evaluate_validation(model, val_loader, vocab_size):
    """
    Evaluates the model on the validation set to get loss and perplexity
    @param model: the char-level LSTM model
    @param val_loader: DataLoader for the validation data (x,y pairs)
    @param vocab_size: number of chars in the vocabulary
    @return the validation loss and perplexity
    """
    model.eval() # putting the model in evaluation mode
    criterion = torch.nn.CrossEntropyLoss() # initating the loss function (CCE)
    val_loss = 0 # initiating validation loss as zero

    with torch.no_grad(): # not tracking gradients (efficiency, not necessary for validation)
        for x, y in val_loader: # iterating through the batches (mini batch)
            logits, _ = model(x) # performing the forward pass to get logits (raw scores)
            loss = criterion(logits.view(-1, vocab_size), y.view(-1)) # computing the loss
            val_loss += loss.item() # updating the total validation loss with new loss

    avg_val_loss = val_loss / len(val_loader) # calculating average validation loss
    perplexity = torch.exp(torch.tensor(avg_val_loss)).item() # calculating perplexity
    print("Validation Loss: ", avg_val_loss, "Validation Perplexity: ", perplexity, "\n")
    return avg_val_loss, perplexity # returning the validation loss and perplexity

def hyperparameter_tuning(vocab_size, train_loader, val_loader, num_samples=3):
    # Hyperparameter tuning:
    best_model = None
    best_val_loss = float('inf')
    best_perplexity = None
    best_config = None
    results = {}
    embed_size = [64, 128] # embedding sizes
    hidden_size = [128, 256] # hidden layer sizes
    num_layers = [1, 2] # number of hidden layers
    learning_rate = [0.002] # learning rates

    for _ in range(num_samples):
        i = random.choice(embed_size)
        j = random.choice(hidden_size)
        k = random.choice(num_layers)
        l = random.choice(learning_rate)

        model = CharLSTM(vocab_size=vocab_size, embed_size=i, hidden_size=j, num_layers=k) # initiating the model
        trained_model, train_losses = train_model(model, train_loader, vocab_size, epochs=3, lr=l) # training the model
        val_loss, val_perplexity = evaluate_validation(model, val_loader, vocab_size)

        results[(i,j,k,l)] = val_loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_perplexity = val_perplexity
            best_model = trained_model
            best_config = (i,j,k,l)

    return best_model, best_config, {"val_loss": best_val_loss, "perplexity": best_perplexity}

def generate_text(model, text_int, char_index, index_char, n_chars=300, temp=1.0):
    """
    Generates text using the trained RNN (LSTM) model
    @param model: the trained char-level model
    @param text_int: the string to start the generation
    @param char_index: mapping from characters to indices
    @param index_char: mapping from indices to characters
    @param n_chars: number of characters to generate
    @param temp: control of randomness (higher = more random)
    @return the randomly generated text based on the model params
    """
    model.eval() # putting the model in evaluation mode
    input_chars = list(text_int) # making list from input text
    input_indices = torch.tensor([[char_index[c] for c in input_chars]], dtype=torch.long) # getting the characters indices
    hidden = None # initiating the hidden state

    with torch.no_grad(): # no gradients
        for i in range(input_indices.shape[1]): # iterating through the input indices
            _, hidden = model(input_indices[:, i:i+1], hidden) # getting the hidden state from the model
        curr_char = input_indices[:, -1].view(1, 1) # getting the current character index
        generated = text_int # starting generated with the input text

        for _ in range(n_chars): # iterating through the number of characters to generate
            logits, hidden = model(curr_char, hidden) # getting the logits and hidden state from trained model
            logits = logits[:, -1, :] / temp # scaling logits by temp for randomness
            probs = TF.softmax(logits, dim=-1) # applying softmax to get the probs of each character
            next_char_index = torch.multinomial(probs, num_samples=1) # getting the index of next character
            next_char = index_char[next_char_index.item()] # getting the character from the index
            generated += next_char # adding the new character to the generated sequence
            curr_char = next_char_index # updating the current character

    return generated

def save_text(output_text, filename):
 """
 Helper function to save the outputted text data to a .txt file
 @param output_text (str): string of outputted text from model
 @param filename (str): location of where to save
 """
 with open(filename, "w", encoding="utf-8") as f:
    f.write(output_text)

def main():
    """Main function for NLP Sentiment"""
    # starting spark and reading in the reddit data
    master_url = sys.argv[1] if len(sys.argv) > 1 else "local[*]"
    spark = create_spark_session(master_url)
    spark.conf.set("spark.sql.legacy.timeParserPolicy", "LEGACY")
    posts_file = "s3a://si408-dsan6000-datasets/project/reddit/parquet/submissions/"
    posts_df = read_parquet(spark, posts_file)

    # PHILADELPHIA
    filtered_df = filter_by_city(posts_df, "philly", subreddit_col="subreddit")
    text, chars, stoi, itos, encoded = normalize(filtered_df, text_col="selftext")
    vocab_size = len(chars)
    train_data, val_data, test_data = splitting_data(encoded)
    train_loader, val_loader, test_loader = processing(train_data, val_data, test_data)
    # best_model, best_config, best_metrics = hyperparameter_tuning(vocab_size, train_loader, val_loader)
    i = 256
    j = 256 
    k = 2
    l = 0.002 
    model = CharLSTM(vocab_size=vocab_size, embed_size=i, hidden_size=j, num_layers=k) 
    best_model, train_losses, val_losses, val_perplexities = train_model(model, train_loader, vocab_size, val_loader=val_loader, epochs=6, lr=l) 
    val_loss, val_perplexity = evaluate_validation(model, val_loader, vocab_size)
    torch.save({ "model_state_dict": best_model.state_dict(), "stoi": stoi, "itos": itos, "vocab_size": vocab_size }, "philly_lstm_model.pt")
    prompt = "in philly"
    print("GENERATED TEXT 1:")
    generated_philly = generate_text(best_model, prompt, stoi, itos, n_chars=300, temp=1.0)
    print(generated_philly)
    plot_losses(train_losses, val_losses)
    plot_perplexity(val_perplexities)
    save_text(generated_philly, './generated_philly.txt')

    # NEW YORK
    # filtered_df_ny = filter_by_city(posts_df, "new york", subreddit_col="subreddit")
    # text_ny, chars_ny, stoi_ny, itos_ny, encoded_ny = normalize(filtered_df_ny, text_col="selftext")
    # vocab_size_ny = len(chars_ny)
    # train_data_ny, val_data_ny, test_data_ny = splitting_data(encoded_ny)
    # train_loader_ny, val_loader_ny, test_loader_ny = processing(train_data_ny, val_data_ny, test_data_ny)
    # model_ny = CharLSTM(vocab_size=vocab_size_ny, embed_size=i, hidden_size=j, num_layers=k) 
    # best_model_ny, train_losses_ny = train_model(model_ny, train_loader_ny, vocab_size_ny, epochs=6, lr=l) 
    # val_loss_ny, val_perplexity_ny = evaluate_validation(model_ny, val_loader_ny, vocab_size_ny)
    # torch.save({ "model_state_dict": best_model_ny.state_dict(), "stoi": stoi_ny, "itos": itos_ny, "vocab_size": vocab_size_ny }, "ny_lstm_model.pt")
    # prompt_ny = "in new york city"
    # print("GENERATED TEXT 1:")
    # generated_ny = generate_text(best_model_ny, prompt_ny, stoi_ny, itos_ny, n_chars=300, temp=1.0)
    # print(generated_ny)
    # save_text(generated_ny, './generated_ny.txt')

    # # LA
    # filtered_df_la = filter_by_city(posts_df, "los angeles", subreddit_col="subreddit")
    # text_la, chars_la, stoi_la, itos_la, encoded_la = normalize(filtered_df_la, text_col="selftext")
    # vocab_size_la = len(chars_la)
    # train_data_la, val_data_la, test_data_la = splitting_data(encoded_la)
    # train_loader_la, val_loader_la, test_loader_la = processing(train_data_la, val_data_la, test_data_la)
    # model_la = CharLSTM(vocab_size=vocab_size_la, embed_size=i, hidden_size=j, num_layers=k) 
    # best_model_la, train_losses_la = train_model(model_la, train_loader_la, vocab_size_la, epochs=6, lr=l) 
    # val_loss_la, val_perplexity_la = evaluate_validation(model_la, val_loader_la, vocab_size_la)
    # torch.save({ "model_state_dict": best_model_la.state_dict(), "stoi": stoi_la, "itos": itos_la, "vocab_size": vocab_size_la }, "la_lstm_model.pt")
    # prompt_la = "in los angeles"
    # print("GENERATED TEXT 1:")
    # generated_la = generate_text(best_model_la, prompt_la, stoi_la, itos_la, n_chars=300, temp=1.0)
    # print(generated_la)
    # save_text(generated_la, './generated_la.txt')

    # # Chicago
    # filtered_df_chi = filter_by_city(posts_df, "chicago", subreddit_col="subreddit")
    # text_chi, chars_chi, stoi_chi, itos_chi, encoded_chi = normalize(filtered_df_chi, text_col="selftext")
    # vocab_size_chi = len(chars_chi)
    # train_data_chi, val_data_chi, test_data_chi = splitting_data(encoded_chi)
    # train_loader_chi, val_loader_chi, test_loader_chi = processing(train_data_chi, val_data_chi, test_data_chi)
    # model_chi = CharLSTM(vocab_size=vocab_size_chi, embed_size=i, hidden_size=j, num_layers=k) 
    # best_model_chi, train_losses_chi = train_model(model_chi, train_loader_chi, vocab_size_chi, epochs=6, lr=l) 
    # val_loss_chi, val_perplexity_chi = evaluate_validation(model_chi, val_loader_chi, vocab_size_chi)
    # torch.save({ "model_state_dict": best_model_chi.state_dict(), "stoi": stoi_chi, "itos": itos_chi, "vocab_size": vocab_size_chi }, "chicago_lstm_model.pt")
    # prompt_chi = "in chicago"
    # print("GENERATED TEXT 1:")
    # generated_chi = generate_text(best_model_chi, prompt_chi, stoi_chi, itos_chi, n_chars=300, temp=1.0)
    # print(generated_chi)
    # save_text(generated_chi, './generated_chicago.txt')

    # # Houston
    # filtered_df_houston = filter_by_city(posts_df, "houston", subreddit_col="subreddit")
    # text_houston, chars_houston, stoi_houston, itos_houston, encoded_houston = normalize(filtered_df_houston, text_col="selftext")
    # vocab_size_houston = len(chars_houston)
    # train_data_houston, val_data_houston, test_data_houston = splitting_data(encoded_houston)
    # train_loader_houston, val_loader_houston, test_loader_houston = processing(train_data_houston, val_data_houston, test_data_houston)
    # model_houston = CharLSTM(vocab_size=vocab_size_houston, embed_size=i, hidden_size=j, num_layers=k) 
    # best_model_houston, train_losses_houston = train_model(model_houston, train_loader_houston, vocab_size_houston, epochs=10, lr=l) 
    # val_loss_houston, val_perplexity_houston = evaluate_validation(model_houston, val_loader_houston, vocab_size_houston)
    # torch.save({ "model_state_dict": best_model_houston.state_dict(), "stoi": stoi_houston, "itos": itos_houston, "vocab_size": vocab_size_houston }, "houston_lstm_model.pt")
    # prompt_houston = "in houston"
    # print("GENERATED TEXT 1:")
    # generated_houston = generate_text(best_model_houston, prompt_houston, stoi_houston, itos_houston, n_chars=300, temp=1.0)
    # print(generated_houston)
    # save_text(generated_houston, './generated_houston.txt')

    # stopping spark
    spark.stop()

if __name__ == "__main__":
    main()

