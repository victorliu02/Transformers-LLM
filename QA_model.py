from pathlib import Path
import urllib.request
import re
from collections import Counter
import numpy as np
import json
import torch
import torch.nn as nn
from torch.nn import functional as F

def download_dataset(filename):
    # Store data beside this Python file
    data_path = Path(__file__).resolve().parent / filename

    # Skip files we already downloaded
    if data_path.exists():
        print(f"Already downloaded: {filename}")
        return data_path

    url = (
        "https://huggingface.co/datasets/roneneldan/"
        f"TinyStories/resolve/main/{filename}"
    )

    print(f"Downloading {filename}...")

    # Download to a temporary file first
    temporary_path = data_path.with_suffix(".download")
    urllib.request.urlretrieve(url, temporary_path)

    # Give it the final filename after the download finishes
    temporary_path.replace(data_path)

    print(f"Finished downloading: {filename}")
    return data_path

def tokenize(text):
    return re.findall(
        r"<\|endoftext\|>|\w+|[^\w\s]",
        text
    )

def build_vocab(train_path, max_vocab_size):
    counts = Counter()

    # Read one line at a time instead of loading the whole file
    with open(train_path, "r", encoding="utf-8") as f:
        for line in f:
            tokens = tokenize(line)
            counts.update(tokens)

    # Reserve IDs for special tokens
    special_tokens = ["<UNK>", "<PAD>", "<|endoftext|>"]

    # Prevent special tokens from appearing twice
    for token in special_tokens:
        counts.pop(token, None)

    available_slots = max_vocab_size - len(special_tokens)

    common_tokens = [
        token
        for token, count in counts.most_common(available_slots)
    ]

    vocab = special_tokens + common_tokens

    stoi = {token: i for i, token in enumerate(vocab)}
    itos = {i: token for i, token in enumerate(vocab)}

    return stoi, itos

def encode(text, stoi):
    tokens = tokenize(text)

    return [
        stoi.get(token, stoi["<UNK>"])
        for token in tokens
    ]

def decode(token_ids, itos):
    tokens = [itos[i] for i in token_ids]

    text = " ".join(tokens)

    # Remove spaces before common punctuation
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)

    return text

#uses encode to encode dataset
def encode_dataset(input_path, output_path, stoi):  
    total_tokens = 0

    with open(input_path, "r", encoding="utf-8") as source:
        with open(output_path, "wb") as destination:
            for line in source:
                token_ids = encode(line, stoi)

                token_array = np.asarray(
                    token_ids,
                    dtype=np.uint32
                )

                token_array.tofile(destination)

                total_tokens += len(token_ids)

    return total_tokens

#for saving encoding, skips building if we already have it
def save_vocab(stoi, vocab_path):
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(stoi, f, ensure_ascii=False)

#returns dictionaries with encoding and decoding value pairs
def load_vocab(vocab_path):
    with open(vocab_path, "r", encoding="utf-8") as f:
        stoi = json.load(f)

    itos = {i: token for token, i in stoi.items()}

    return stoi, itos

#reads binary file and returns training sequence
def load_encoded_data(file_path):
    return np.memmap(
        file_path,
        dtype=np.uint32,
        mode="r"
    )

#get training batches, base and target, can start in the middle of dataset
def get_batches(
    data,
    batch_size,
    block_size,
    device,
    start_sequence=0,
):
    num_sequences = (len(data) - 1) // block_size

    for sequence_start in range(
        start_sequence, num_sequences, batch_size
    ):
        current_batch_size = min(
            batch_size,
            num_sequences - sequence_start
        )

        start = sequence_start * block_size
        end = start + current_batch_size * block_size

        chunk = np.array(
            data[start:end + 1],
            dtype=np.int64
        )

        chunk = torch.from_numpy(chunk)

        x = chunk[:-1].reshape(current_batch_size, block_size)
        y = chunk[1:].reshape(current_batch_size, block_size)

        yield x.to(device), y.to(device)

#self attention layers
class Head(nn.Module):
    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        self.register_buffer(
            "tril",
            torch.tril(torch.ones(block_size, block_size))
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  #runs when called
        B, T, C = x.shape

        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * k.size(-1)**-0.5

        wei = wei.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v

        return out

class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        head_size = n_embd // n_head

        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout)
            for _ in range(n_head)
        ])

        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):  #runs each head's forward, then operate
        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        out = self.proj(out)
        out = self.dropout(out)

        return out

#feed forward layers
class FeedForward(nn.Module):
    def __init__(self, n_embd, dropout):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()

        self.sa = MultiHeadAttention(
            n_embd, n_head, block_size, dropout
        )

        self.ffwd = FeedForward(n_embd, dropout)

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))

        return x

#creates embeddings and x used for future layers
class LanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        n_embd,
        n_head,
        n_layer,
        block_size,
        dropout,
    ):
        super().__init__()

        self.block_size = block_size

        self.token_embedding_table = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding_table = nn.Embedding(
            block_size, n_embd
        )

        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout)
            for _ in range(n_layer)
        ])

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    #takes in pre-prediction tokens and targets
    def forward(self, idx, targets=None):
        B, T = idx.shape

        token_embeddings = self.token_embedding_table(idx)

        positions = torch.arange(T, device=idx.device)
        position_embeddings = self.position_embedding_table(
            positions
        )

        x = token_embeddings + position_embeddings

        x = self.blocks(x)
        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(B * T, -1),
                targets.reshape(B * T)
            )

        return logits, loss

    #generates output
    @torch.no_grad()   #disables gradient
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # Keep only the context that fits our model
            idx_cond = idx[:, -self.block_size:]

            logits, _ = self(idx_cond)

            # Predict what follows the final input token
            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=-1)

            # Sample one next-token ID
            idx_next = torch.multinomial(
                probs, num_samples=1
            )

            # Append it to the sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

def train_model(
    model,
    optimizer,
    train_data,
    val_data,
    batch_size,
    block_size,
    epochs,
    device,
    stoi,
    model_config,
    checkpoint_path,
    save_interval,
    start_epoch=0,
    start_sequence=0,
):
    model.train()

    #helpgul for visualizing progress
    num_sequences = (len(train_data) - 1) // block_size
    steps_per_epoch = (num_sequences + batch_size - 1) // batch_size
    total_steps = steps_per_epoch * epochs

    print(f"Steps per epoch: {steps_per_epoch:,} | "f"Total training steps: {total_steps:,}")

    for epoch in range(start_epoch, epochs):
        next_sequence = start_sequence

        batches = get_batches(
            train_data,
            batch_size,
            block_size,
            device,
            start_sequence=start_sequence,
        )

        for step, (x, y) in enumerate(batches, start=1):
            logits, loss = model(x, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            next_sequence += x.size(0)

            #saves next sequence so we can continue training
            if step % save_interval == 0:
                save_checkpoint(
                    model,
                    optimizer,
                    stoi,
                    model_config,
                    checkpoint_path,
                    epoch=epoch,
                    next_sequence=next_sequence,
                )

            
            epoch_step = (start_sequence + batch_size - 1) // batch_size + step

            completed_steps = epoch * steps_per_epoch + epoch_step

            if step % 100 == 0 or epoch_step == steps_per_epoch:
                progress = 100 * completed_steps / total_steps

                print(
                    f"Epoch {epoch + 1}/{epochs} | "
                    f"Step {completed_steps:,}/{total_steps:,} | "
                    f"{progress:.2f}% complete | "
                    f"Loss {loss.item():.4f}"
                )

        # This epoch finished. Continue at the next epoch.
        save_checkpoint(
            model,
            optimizer,
            stoi,
            model_config,
            checkpoint_path,
            epoch=epoch + 1,
            next_sequence=0,
        )

        val_loss = evaluate_model(
            model,
            val_data,
            batch_size,
            block_size,
            device,
        )

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"validation loss {val_loss:.4f}"
        )

        start_sequence = 0


#saves trained model's encoding dictionary, weights, and training position if ended early
def save_checkpoint(
    model,
    optimizer,
    stoi,
    model_config,
    path,
    epoch=0,
    next_sequence=0,
):
    path = Path(path)
    temporary_path = path.with_suffix(".tmp")

    checkpoint = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "stoi": stoi,
        "model_config": model_config,
        "epoch": epoch,
        "next_sequence": next_sequence,
    }

    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)

def load_checkpoint(path, device):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    model_config = checkpoint["model_config"]

    model = LanguageModel(**model_config)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)

    stoi = checkpoint["stoi"]
    itos = {i: token for token, i in stoi.items()}

    return model, stoi, itos, checkpoint

#evaluates loss for all validation data
@torch.no_grad()
def evaluate_model(model, val_data, batch_size, block_size, device):
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0

    batches = get_batches(
        val_data, batch_size, block_size, device
    )

    for x, y in batches:
        _, loss = model(x, y)

        token_count = y.numel()

        total_loss += loss.item() * token_count
        total_tokens += token_count

    model.train(was_training)

    if total_tokens == 0:
        raise ValueError("Validation data is too short for block_size")

    return total_loss / total_tokens