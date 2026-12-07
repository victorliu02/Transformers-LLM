from types import SimpleNamespace
from GPT import train

config = SimpleNamespace(
    input_file="tiny_shakespeare.txt", #Training text file
    batch_size=16,          # Sequences processed together
    max_iters=5000,        # Number of training updates
    eval_interval=100,      # Updates between loss reports
    eval_iters=200,         # Batches used for each loss estimate
    learning_rate=1e-3,
    block_size=32,          # Context length in characters
    n_embd=64,             # Numbers in each token's embedding
    n_layer=4,              # Transformer blocks
    n_head=4,               # Must divide n_embd evenly
    dropout=0.0,
    seed=1337,
    generate_tokens=1000,   # Characters generated after training
)

if __name__ == "__main__":
    train(config)
