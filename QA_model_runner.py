import torch
from QA_model import (
    download_dataset,
    build_vocab,
    encode_dataset,
    save_vocab,
    load_vocab,
    load_encoded_data,
    LanguageModel,
    train_model,
    load_checkpoint,
    encode,
    decode,
)

# Dataset files
english_train_file = "TinyStories-train.txt"
english_val_file = "TinyStories-valid.txt"

# Word vocabulary
max_vocab_size = 30000

# Model settings
batch_size = 16   #how many in parallel
block_size = 128
n_embd = 256
n_head = 4
n_layer = 4
dropout = 0.1

# Training settings
resume_training = True
learning_rate = 3e-4
epochs = 1
save_interval = 1000  #for large datasets

#generation prompt
generate = True
prompt = "Once upon a time"

if __name__ == "__main__":
    train_path = download_dataset(english_train_file)
    val_path = download_dataset(english_val_file)

    vocab_path = train_path.with_name("vocab.json")
    train_bin_path = train_path.with_suffix(".bin")
    val_bin_path = val_path.with_suffix(".bin")

    #checks if file is already there
    vocab_rebuild = not vocab_path.exists() 
    #rebuilds encoding
    if vocab_rebuild:
        print("Building vocab json")
        stoi, itos = build_vocab(train_path, max_vocab_size)
        save_vocab(stoi, vocab_path)
        print("Finished building vocab")
    else:
        stoi, itos = load_vocab(vocab_path)

    vocab_size = len(stoi)
    #rebuild numeric translation
    if vocab_rebuild or not train_bin_path.exists():   
        print("Building training encoding")
        encode_dataset(train_path, train_bin_path, stoi)
        print("Finished building training encoding")


    if vocab_rebuild or not val_bin_path.exists():
        print("Building validation encoding")
        encode_dataset(val_path, val_bin_path, stoi)
        print("Finished building validation encoding")

    train_token_count = train_bin_path.stat().st_size // 4
    val_token_count = val_bin_path.stat().st_size // 4

    print()
    print(f"Training tokens: {train_token_count:,} | Validation tokens: {val_token_count:,}")

    #loads numeric encoding
    train_data = load_encoded_data(train_bin_path)
    val_data = load_encoded_data(val_bin_path)

    torch.manual_seed(1337)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    #set up parameters for model
    model_config = {
            "vocab_size": vocab_size,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "block_size": block_size,
            "dropout": dropout,
        }
    
    checkpoint_path = train_path.with_name("english_model.pt")

    checkpoint = None

    #loads checkpoint if it exists
    if resume_training and checkpoint_path.exists():
        #restores model from last training session
        model, saved_stoi, itos, checkpoint = load_checkpoint(
            checkpoint_path, device
        )

        if saved_stoi != stoi:
            raise ValueError("Checkpoint vocabulary differs from the dataset vocabulary")

        if checkpoint["model_config"] != model_config:
            raise ValueError("Runner model settings differ from the checkpoint")
    else:
        model = LanguageModel(**model_config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
    )

    #restore optimizer state
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    start_epoch = 0
    start_sequence = 0
    #gets training position
    if checkpoint is not None:
        start_epoch = checkpoint.get("epoch", 0)
        start_sequence = checkpoint.get("next_sequence", 0)
    
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {parameter_count:,} ({parameter_count / 1e6:.2f} million)")

    train_model(
        model=model,
        optimizer=optimizer,
        train_data=train_data,
        val_data=val_data,
        batch_size=batch_size,
        block_size=block_size,
        epochs=epochs,
        device=device,
        stoi=stoi,
        model_config=model_config,
        checkpoint_path=checkpoint_path,
        save_interval=save_interval,
        start_epoch=start_epoch,
        start_sequence=start_sequence,
    )

    if generate:
        model.eval()

        prompt_ids = encode(prompt, stoi)

        context = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=device,
        )

        generated = model.generate(
            context,
            max_new_tokens=200,
        )

        token_ids = generated[0].tolist()

        print(decode(token_ids, itos))

    #first checkpoint learns english

