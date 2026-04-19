# Character-Level GPT for French Poetry Generation

This project implements a character-level decoder-only Transformer (GPT-style model) for poetry generation.  
The model was trained on a cleaned French poetry corpus and used to study how poetic structure emerges during training.

## Project goals

The main goals of the project were:

- to implement a character-level autoregressive Transformer from scratch in PyTorch,
- to train it on a poetry corpus,
- to explore the effect of a small number of hyperparameters,
- to analyse whether structural properties of the training corpus reappear in the generated poems.

## Repository structure

src/
    dataset.py
    model.py
    new_train.py
    plot_losses.py
    compare_experiments.py
    generate_from_prompt.py

figures/
    loss_curve_baseline.png
    compare_context_val_loss.png
    compare_layers_val_loss.png
    compare_lr_val_loss.png

outputs/
    sample generated at different step with form .txt
    train_log_baseline.csv

data/
    poems.txt 