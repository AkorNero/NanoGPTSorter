# NanoGPTSorter

NanoGPTSorter is a small decoder-only transformer, written from scratch in PyTorch, that learns to sort short sequences of letters. Give it `D B A` and it generates `A B D`, one token at a time.

I built it to understand GPT-style models from the inside: attention, masking, training and autoregressive decoding. Sorting is a good toy task for this because every answer can be checked exactly, so it is easy to see whether the model has learned the rule or not.

This is the first stage of a larger project. Next I plan to write a byte pair encoding (BPE) tokenizer and turn this model into a small nanoGPT language model trained on Wikipedia text (see [What's next](#whats-next)).

## Technologies

- **Python 3.14** and **uv** for the environment and the locked dependencies.
- **PyTorch**: the model, training loop and inference. Attention is implemented by hand, without `nn.MultiheadAttention` or `nn.Transformer`.
- **MLflow**: experiment tracking. It records hyperparameters, metrics for each epoch and a model checkpoint for each epoch, and is used to pick the best checkpoint.
- **Pydantic** and **PyYAML**: load the training config from YAML and check its values before training starts.
- **python-dotenv**: reads `CONFIG_PATH` from a `.env` file.

## Features

- **A GPT-style model built from scratch** ([model/transformer.py](model/transformer.py)): token and positional embeddings, pre-LayerNorm transformer blocks with a GELU MLP, and an output head whose weights are shared with the token embedding. With the default config it has about 86K parameters.
- **Causal self-attention written by hand** ([model/multi_head_via_single_head_attention.py](model/multi_head_via_single_head_attention.py)): each head is its own module with Q, K and V projections and a lower-triangular mask. The heads are then concatenated and projected.
- **A small tokenizer** ([data/tokenizer.py](data/tokenizer.py)): 13 tokens, made up of the letters `A` to `J` plus `[PAD]`, `[SEP]` and `[EOS]`.
- **Loss masked to the answer**: each example is `input [SEP] sorted [EOS] [PAD]…`. The input and padding positions are set to `-100`, so the model is only trained on the sorted part and the end token.
- **No overlap between splits**: unique sequences are generated once and then split into train, validation and test sets.
- **Two accuracy metrics**: token-level accuracy (the share of answer tokens that are correct) and sequence-level accuracy (the share of sequences sorted perfectly).
- **Best checkpoint selection**: after training, the epoch with the highest validation sequence-level accuracy is reloaded from MLflow, logged with an input/output signature, saved to `weights/model.pt` and scored on the test set.
- **Command-line inference** ([scripts/infer.py](scripts/infer.py)): sorts a sequence given as arguments, or asks for one interactively. It uses greedy decoding until `[EOS]`.
- **Pretrained weights** in [weights/model.pt](weights/model.pt), so inference works without training first.

## The process

1. **Architecture first.** I started with the model: the tokenizer, a single attention head with a causal mask, multi-head attention built from those heads, and the transformer block. The training and inference scripts were still empty files at this point.
2. **Making it train.** Next I wrote the MLflow training loop and the inference script. While doing this I changed the dataset. At first it created a random sequence each time `__getitem__` was called, which gave no fixed splits and allowed train and test to overlap. I replaced it with a fixed set of unique sequences split into train, validation and test.
3. **Measuring the right thing.** Loss alone did not tell me whether the model could sort, so I added token-level and sequence-level accuracy. In the same commit I fixed a bug where the model applied softmax before `cross_entropy`.
4. **Clean-up.** Finally I reorganised the MLflow logging around per-epoch metrics and checkpoints, added best-checkpoint selection and a final test evaluation, and tightened the config validation.

## What I learned

- **`cross_entropy` expects raw logits.** My first version applied `softmax` in the forward pass and then passed the result to `F.cross_entropy`, which applies `log_softmax` again. Training still ran, but the gradients were squashed. The model should return logits, and softmax should be applied only where probabilities are actually needed.
- **Setting a target to `-100` is a simple way to choose what the model learns.** `ignore_index=-100` let me leave the unsorted input and the padding out of the loss, so the model is only graded on the part it has to produce.
- **For a task with exact answers, sequence-level accuracy is the metric that matters.** Token accuracy can look high while most sequences still have one token wrong. That is why I select the best checkpoint by sequence-level accuracy.
- **Random data needs fixed splits.** Creating samples on the fly is convenient, but without a fixed pool there is no honest test set. Generating unique sequences once and splitting them solved this.
- **A causal mask must be sliced to the current length.** During generation the input grows one token at a time, so the registered `block_size × block_size` mask has to be cut to `T × T` on every forward pass.

## What's next

The sorter was my way of checking the architecture on a task with exact answers. The next step is to use the same model for real text:

1. **Byte pair encoding tokenizer.** I plan to write my own BPE tokenizer to replace the 13-token letter vocabulary, training merges from raw text and adding encoding and decoding.
2. **From sorter to nanoGPT.** I plan to make the model a general next-token language model. This means removing the sorting-specific data pipeline, loss masking and metrics, and increasing the context length and model size.
3. **Training on Wikipedia.** I plan to prepare a Wikipedia text dataset, train the model on it and generate text from it, keeping MLflow for experiment tracking.

## How it can be improved

- Read the input limits (letters `A` to `J`, 1 to 5 tokens) from the config instead of hard-coding them in the inference script.
- Add a KV cache for generation. `model/cache.py` is an empty placeholder, so each step currently recomputes attention over the whole prefix.
- Replace the per-head loop with a single batched attention computation, or compare it against `torch.nn.functional.scaled_dot_product_attention`.
- Make the MLflow tracking URI configurable. It is fixed at `http://localhost:5001`.
- Set a random seed so that runs can be reproduced.
- Add unit tests for the tokenizer, the loss masking and the model's output shapes.
- Remove or update `main.py`, a leftover scratch file that calls `SorterDataset` with an older signature.

## Running the project

### Prerequisites

- [uv](https://docs.astral.sh/uv/). It installs Python 3.14 for you if needed.
- Optionally, a CUDA GPU. The config asks for `cuda` and falls back to CPU when no GPU is available.

### Setup

```bash
git clone https://github.com/AkorNero/NanoGPTSorter.git
cd NanoGPTSorter
uv sync
```

Create a `.env` file in the project root that points to the training config:

```bash
echo "CONFIG_PATH=configs/train_config.yaml" > .env
```

Run the commands below from the project root, as modules (`python -m scripts.…`), so that the `data`, `model` and `utils` packages can be imported.

### Sort a sequence with the pretrained model

```bash
uv run python -m scripts.infer D B I A G
```

The script prints the original sequence and the model's sorted version, which should be `A B D G I`.

Run it without arguments to be asked for a sequence instead. Inputs must be 1 to 5 letters from `A` to `J`, separated by spaces.

### Train

Training logs to an MLflow server at `http://localhost:5001`, so start one first:

```bash
uv run mlflow server --port 5001
```

Then, in a second terminal:

```bash
uv run python -m scripts.train
```

You can change the hyperparameters in [configs/train_config.yaml](configs/train_config.yaml). Training overwrites `weights/model.pt` with the best checkpoint, and results can be viewed in the MLflow UI at `http://localhost:5001`.

### Tests

There is no test suite yet. The test-set loss and accuracies printed at the end of training are the main check.

## Licence

GPL-3.0. See [LICENSE](LICENSE).
