# Transformers-LLM

Setup
Install Python and PyTorch, then download or clone this repository.

*Training in progress, but you will be able to download a .pt file with learned weights. You will also need the matching vocabulary JSON file.

To run the model you only need the model runner files, I put all the training parameters in there so it is easy to navigate. 

Generate Text
1. Place the checkpoint and vocabulary files in the same folder as your runner.
2. Set the model parameters to match the configuration used during training. 
3. Load the checkpoint and vocabulary, with training disabled.
4. Enter a starting prompt and run the generation script.

Train the Model
To train your own version, configure the dataset paths and training settings in the runner, then start training. Save both the checkpoint and its matching vocabulary for later use.

Limitations
This model generates text based on its training data. It is not an instruction-tuned chatbot.

Settings for QA runner
# Dataset files
english_train_file = "TinyStories-train.txt"
english_val_file = "TinyStories-valid.txt"

# Word vocabulary
max_vocab_size = 30000

# Model settings
batch_size = 16
block_size = 128
n_embd = 256
n_head = 4
n_layer = 4
dropout = 0.1

# Training settings
resume_training = True
learning_rate = 3e-4
epochs = 1
save_interval = 1000

#generation prompt
generate = True
prompt = "Once upon a time"
