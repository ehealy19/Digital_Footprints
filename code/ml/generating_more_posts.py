import torch.nn as nn
import torch
import torch.nn.functional as TF
import platform
import torch
platform.processor()
import csv

class CharLSTM(nn.Module): # inherits from nn.Module
    def __init__(self, vocab_size, embed_size, hidden_size, num_layers):
        """
        defines an LSTM for character-level modeling
        @param vocab_size: number of characters in the vocabulary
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
    
def load_trained_model(model_path, embed_size, hidden_size, num_layers):
    checkpoint = torch.load(model_path, map_location="cpu")

    vocab_size = checkpoint["vocab_size"]
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]

    model = CharLSTM(
        vocab_size=vocab_size,
        embed_size=embed_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, stoi, itos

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

def append_to_csv(filepath, city, prompt, generated_text):
    with open(filepath, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([city, prompt, generated_text])

def main():
    i = 256
    j = 256 
    k = 2
    l = 0.002 

    # Philadelphia
    model_philly, stoi, itos = load_trained_model(
            "./data/models/philly_lstm_model.pt",
            embed_size=i,
            hidden_size=j,
            num_layers=k
    )
    prompt = 'philly'
    generated_philly = generate_text(model_philly, prompt, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="philly", prompt=prompt,generated_text=generated_philly)

    prompt1 = 'cheesesteaks'
    generated_philly1 = generate_text(model_philly, prompt1, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="philly", prompt=prompt1,generated_text=generated_philly1)

    prompt2 = 'eagles'
    generated_philly2 = generate_text(model_philly, prompt2, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="philly", prompt=prompt2,generated_text=generated_philly2)

    # New York City
    model_nyc, stoi, itos = load_trained_model(
            "./data/models/ny_lstm_model.pt",
            embed_size=i,
            hidden_size=j,
            num_layers=k
    )
    prompt = 'pizza'
    generated_nyc = generate_text(model_nyc, prompt, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="nyc", prompt=prompt,generated_text=generated_nyc)

    prompt1 = 'giants'
    generated_nyc1 = generate_text(model_nyc, prompt1, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="nyc", prompt=prompt1,generated_text=generated_nyc1)

    prompt2 = 'nyc'
    generated_nyc2 = generate_text(model_nyc, prompt2, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="nyc", prompt=prompt2,generated_text=generated_nyc2)

    # Los Angeles
    model_la, stoi, itos = load_trained_model(
            "./data/models/la_lstm_model.pt",
            embed_size=i,
            hidden_size=j,
            num_layers=k
    )
    prompt = 'rams'
    generated_la = generate_text(model_la, prompt, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="la", prompt=prompt,generated_text=generated_la)

    prompt1 = 'traffic'
    generated_la1 = generate_text(model_la, prompt1, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="la", prompt=prompt1,generated_text=generated_la1)

    prompt2 = 'la'
    generated_la2 = generate_text(model_la, prompt2, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="la", prompt=prompt2,generated_text=generated_la2)

    # Chicago
    model_chi, stoi, itos = load_trained_model(
            "./data/models/chicago_lstm_model.pt",
            embed_size=i,
            hidden_size=j,
            num_layers=k
    )
    prompt = 'bears'
    generated_chi = generate_text(model_chi, prompt, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="chicago", prompt=prompt,generated_text=generated_chi)

    prompt1 = 'pizza'
    generated_chi1 = generate_text(model_chi, prompt1, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="chicago", prompt=prompt1,generated_text=generated_chi1)

    prompt2 = 'chicago'
    generated_chi2 = generate_text(model_chi, prompt2, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="chicago", prompt=prompt2,generated_text=generated_chi2)

    # Houston
    model_hou, stoi, itos = load_trained_model(
            "./data/models/houston_lstm_model.pt",
            embed_size=i,
            hidden_size=j,
            num_layers=k
    )
    prompt = 'texans'
    generated_hou = generate_text(model_hou, prompt, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="houston", prompt=prompt,generated_text=generated_hou)

    prompt1 = 'in houston'
    generated_hou1 = generate_text(model_hou, prompt1, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="houston", prompt=prompt1,generated_text=generated_hou1)

    prompt2 = 'energy'
    generated_hou2 = generate_text(model_hou, prompt2, stoi, itos, n_chars=300, temp=1.0)
    append_to_csv("./data/csv/ml/generated_city_posts.csv", city="houston", prompt=prompt2,generated_text=generated_hou2)

if __name__ == "__main__":
    main()