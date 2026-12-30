import os
import urllib.request
import torch
import torch.nn as nn
from torch.nn import functional as F

if not os.path.exists("input.txt"):
    url = "https://www.gutenberg.org/cache/epub/2000/pg2000.txt"
    urllib.request.urlretrieve(url, "input.txt")

with open("input.txt", "r", encoding="utf-8") as f:
    text = f.read()

inicio = text.find("En un lugar de la Mancha") #Find the start of the text El Quijote
inicio = text.rfind("Capítulo primero", 0, inicio) #Find the actual start instead of the index where this would be found
fin = text.find("*** END OF")                       
text = text[inicio:fin] #Cut the file to the actual text

#hiperparameters
batch_size = 64
block_size = 256
max_iterations = 5000
device = 'cuda' if torch.cuda.is_available() else 'cpu'
learning_rate = 3e-4
estimate_loss_iterations = 200
eval_interval = 1000
char_embedding_dimensions = 384
num_heads = 6
n_blocks = 6
dropout = 0.02


#Map characters to integers and viceversa
chars = sorted(list(set(text)))
alphabet_size = len(chars)
stoi = { ch:i for i,ch in enumerate(chars)} #Char mapping
itos = { i:ch for i,ch in enumerate(chars)} #Integer mapping
encode = lambda s: [stoi[c] for c in s]
decode = lambda il: ''.join(itos[i] for i in il)


#Separate training data from validation data
n = int(0.9*len(text))
enc_text = torch.tensor(encode(text), dtype=torch.long)
train_data = enc_text[:n]
val_data = enc_text[n:]

#Create batches of size batch_size
def get_batch(split):
    data = train_data if split == "train" else val_data #Choose which type of data to use
    inx = torch.randint(len(data)-block_size, (batch_size,)) #Random indexex
    x = torch.stack([data[i:i+block_size] for i in inx]) #Matrix of inputs
    y = torch.stack([data[1+i:1+i+block_size] for i in inx]) #Matrix of targets
    x = x.to(device)
    y = y.to(device) 
    return x, y


#Estimate loss of multiple batches to get a more general idea
@torch.no_grad
def estimate_loss():
    out = {}
    m.eval()
    for mode in ["train", "val"]:
        loss_buffer = torch.zeros(estimate_loss_iterations)
        for i in range(estimate_loss_iterations):
            x, y = get_batch(mode)
            logits, loss = m(x, y)
            loss_buffer[i] = loss.item()
        out[mode] = loss_buffer.mean()
    m.train()
    return out


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(char_embedding_dimensions, head_size, bias=False) #Sucks the dimensions of the token and outs the key
        self.query = nn.Linear(char_embedding_dimensions, head_size, bias=False) #Same as key
        self.value = nn.Linear(char_embedding_dimensions, head_size, bias=False) #Same as key
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) #Triangular matrix to later substitute the 0s with -inf
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * C**-0.5 #(B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) #Substitute 0s with -inf
        wei = F.softmax(wei, dim=-1) #Make the probabilities along the last dimension
        wei = self.dropout(wei)
        out = wei @ v #(B, T, C)
        return out


class MultiHead(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)]) #Create multiple heads and put them in a list
        self.proj_layer = nn.Linear(char_embedding_dimensions, char_embedding_dimensions) #We add this layer to mix the information each head learned
        self.dropout = nn.Dropout(dropout)

    def forward(self, xInput):
        xInput = torch.cat([head(xInput) for head in self.heads], dim=-1) #Concatenate the lists to make the entire vector
        return self.dropout(self.proj_layer(xInput))


class FeedForward(nn.Module):
    def __init__(self, ced): #ced is character embedding dimensions
        super().__init__()
        #Simple layer
        self.feed_forward = nn.Sequential(
            nn.Linear(ced, 4 * ced),
            nn.ReLU(),
            nn.Linear(4 * ced, ced),#We add this layer because the Xs of the deactivated neurons wont change(Unnecesary limitation)(Projection)
            nn.Dropout(dropout)
        )
        

    def forward(self, xInput):
        return self.feed_forward(xInput)


class Block(nn.Module):
    def __init__(self, ced, num_heads):
        super().__init__()
        #Initialize block parts
        self.mulHeads = MultiHead(num_heads, ced//num_heads) 
        self.ff = FeedForward(ced)
        #Two Layer Norms, one before sa heads and one before feed forward
        self.ln1 = nn.LayerNorm(ced) #Layer normalization that works upon each token embedding
        self.ln2 = nn.LayerNorm(ced) #Same

    def forward(self, xInput):
        #Run the block
        #Self note: We put sum the Xs because the first blocks gradients 
        # will be very small so they wont train efficiently. Adding the sum adds a 1 to the
        #gradient so it moves faster
        out = xInput + self.mulHeads(self.ln1(xInput))
        out = out + self.ff(self.ln2(xInput))
        return out

#Bigram model(No context whatsoever, it only looks to the current character)
class BigramLanguageModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.token_embeddings = nn.Embedding(alphabet_size, char_embedding_dimensions) #(nInputs, sizeInputs, alphabet_size) selfNote: for each index it substitutes the index with the corresponding row of the embedding
        self.position_embeddings = nn.Embedding(block_size, char_embedding_dimensions) #Embeddings for positions
        self.logits_head = nn.Linear(char_embedding_dimensions, alphabet_size) #Layer to obtain the logits
        #Create blocks instead of a single block separated
        self.blocks = nn.Sequential(*[Block(char_embedding_dimensions, num_heads=4) for _ in range(n_blocks)])
        self.layer_norm = nn.LayerNorm(char_embedding_dimensions)

    def forward(self, x, y=None):
        B, T = x.shape
        tok_embeddings = self.token_embeddings(x) #retrieve embedding of each character (B, T, char_embedding_dimension)
        pos_embeddings = self.position_embeddings(torch.arange(T, device = device)) #Retrieve position embeddings
        newX = tok_embeddings + pos_embeddings
        newX = self.blocks(newX)
        newX = self.layer_norm(newX)
        logits = self.logits_head(newX) #We pass through the layer to obtain the logits (B, T, alphabet_size)
        if y == None:
            loss = None
        else:
            n, s, aS = logits.shape
            logits = logits.view(n*s, aS) #Changes the view to this: Dim1 = chars downward. Dim2 is the embedding of the corresponding char.
            target = y.view(-1) #Change the view of targets too to align it with logits
            loss = F.cross_entropy(logits, target)
        return logits, loss

    def generate(self, x, max_tokens):
        for _ in range(max_tokens):
            cut_x = x[:, -block_size:] #Keep only the last block_size characters
            logits, loss = self(cut_x) #Get the logits
            logits = logits[:,-1,:] #Take the logits of the last characters of each batch
            probs = F.softmax(logits, dim=1) #Softmax to get probs
            next_token = torch.multinomial(probs, num_samples=1) #Choose one character
            x = torch.cat((x, next_token), dim=1) #Append it to our inputs
        return x

#Create the model and optimizer
m = BigramLanguageModel()
m = m.to(device)
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
#loop to train
for i in range(max_iterations):

    if i % eval_interval == 0:
        average_loss = estimate_loss()
        print(f"Iteration {i} -> Training data loss: {average_loss['train']} Val data loss: {average_loss['val']}")

    inputs, targets = get_batch("train") #New batch
    logits, loss = m(inputs, targets)   #Calculate logits and loss. New operations graph
    optimizer.zero_grad() #Put previous calculated gradients to zero
    loss.backward() #Calculate new gradients. Graph memory is liberated.
    optimizer.step() #Update values against the gradient


#Example: the model continues a given text
prompt = ""
example = torch.tensor([encode(prompt)], dtype=torch.long, device=device) #(1, T) a batch with a single example

with torch.no_grad(): #We are not training, so no gradients needed
    generated = m.generate(example, max_tokens=500)

print(decode(generated[0].tolist()))



