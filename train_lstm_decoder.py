import ast
import numpy as np
import os
import torch
import time
import torch.optim
import torch.utils.data
import pandas as pd
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from models import Encoder, DecoderWithAttention, Model
from my_datasets import CaptionDataset
from utils import *
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
import configparser
import pickle
from nltk.translate.meteor_score import meteor_score
from statistics import mean
from torchsummary import summary
from tqdm.auto import tqdm


def extract_and_save_embeddings(encoder, loader, device, out_dir, split_name):
    encoder = encoder.to(device).eval()
    os.makedirs(os.path.join(out_dir, split_name), exist_ok=True)

    with torch.no_grad():
        for i, batch_tuple in enumerate(loader):
            # DataLoader yields (ecg_batch, caps, caplens); we only need ecg_batch
            if isinstance(batch_tuple, (list, tuple)) and len(batch_tuple) >= 1:
                ecg_batch = batch_tuple[0].to(device)  # (B, C, T)
            else:
                ecg_batch = batch_tuple.to(device)

            # Forward encoder only -> (B, 512, encoded_len)
            embeds = encoder(ecg_batch)

            # Save one file per batch
            out_path = os.path.join(out_dir, split_name, f"batch_{i:05d}.pt")
            torch.save(embeds.cpu(), out_path)


output_folder = "./"

# Experiment manager
# task = Task.init(project_name="ECG comment generation", task_name="decoder")

# Data parameters
config = configparser.ConfigParser()
# config.read(os.path.join("configs", "config_ecg_commented_toy.ini"))
config.read(os.path.join("configs", "config_train_lstm_decoder.ini"))

# Print the contents of the config file
for section in config.sections():
    print(f'[{section}]')
    for key, value in config.items(section):
        print(f'{key} = {value}')
    print()

# decoder_config_dict = {section: dict(config.items(section)) for section in config.sections()
#                        if section == "decoder_parameters"}


paths = config["file_names_and_paths"]
data_folder = paths["dataset_folder"]
model_name = paths["model_name"]

# Encoder parameters
encoder_blocks = config.getint("encoder_parameters", "num_blocks")
encoded_ecg_size = config.getint("encoder_parameters", "encoded_ecg_size")
kernel_size_str = config.get("encoder_parameters", "kernel_size")
kernel_size = ast.literal_eval(kernel_size_str)
stem_kernel_size = config.getint("encoder_parameters", "stem_kernel_size")
# Decoder parameters
# dimension of attention linear layers
attention_dim = config.getint("decoder_parameters", "attention_dim")
# dimension of encoder output (ResNet)
encoder_dim = config.getint("decoder_parameters", "encoder_dim")
# dimension of decoder RNN
decoder_dim = config.getint("decoder_parameters", "decoder_dim")
# dimension of word embeddings
emb_dim = config.getint("decoder_parameters", "emb_dim")
dropout = config.getfloat("decoder_parameters", "dropout")
layers = config.getint("decoder_parameters", "layers")

# Training parameters
max_caption_length = config.getint("training_parameters", "max_caption_length")
epochs = config.getint("training_parameters", "epochs")
batch_size = config.getint("training_parameters", "batch_size")
# learning rate for encoder if fine-tuning
encoder_lr = config.getfloat("training_parameters", "encoder_lr")
# learning rate for decoder
decoder_lr = config.getfloat("training_parameters", "decoder_lr")
# clip gradients at an absolute value of
grad_clip = config.getfloat("training_parameters", "grad_clip")
# regularization parameter for 'doubly stochastic attention', as in the paper
alpha_c = config.getfloat("training_parameters", "alpha_c")
# print training/validation stats every __ batches
print_freq = config.getint("training_parameters", "print_freq")
early_stopping_trigger = config.getint(
    "training_parameters", "early_stopping_trigger")
train_teacher_forcing_probability = config.getfloat(
    "training_parameters", "train_teacher_forcing_probability")
val_teacher_forcing = config.getboolean(
    "training_parameters", "val_teacher_forcing")
sanity_check = config.getboolean("training_parameters", "sanity_check")
normalize_ds = config.getboolean("training_parameters", "normalize_ds")
adjust_learning_rate_after = config.getint(
    "training_parameters", "adjust_learning_rate_after")

debug_mode = config.getboolean("training_parameters", "debug_mode")
# Use device from config if provided (cpu / mps / cuda)
dev_str = config.get("training_parameters", "device").strip().lower()

if dev_str == "cpu":
    # hard-disable MPS to avoid accidental use
    os.environ["PYTORCH_MPS_DISABLE"] = "1"
    device = torch.device("cpu")
elif dev_str == "mps":
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
elif dev_str == "cuda":
    device = torch.device(
        "cuda") if torch.cuda.is_available() else torch.device("cpu")
else:
    # fallback if something unexpected is in the config
    device = torch.device("cpu")

print(device)
# sets device for model and PyTorch tensors


def calculate_total_parameters(model):
    total_params = model.encoder.get_num_params() + model.decoder.get_num_params()
    return total_params


def main():
    print(device)
    global_start = time.time()

    """
    Training and validation.
    """
    print("############################################")
    print("trained model will be " + model_name)
    print("folder used is " + data_folder)
    print("############################################")

    train_ds = CaptionDataset(data_folder, 'TRAIN')
    val_ds = CaptionDataset(data_folder, 'VAL')
    test_ds = CaptionDataset(data_folder, 'TEST')

    if train_ds.secgs.ndim == 2:
        train_ds.secgs = np.expand_dims(train_ds.secgs, 1)
        val_ds.secgs = np.expand_dims(val_ds.secgs, 1)
        test_ds.secgs = np.expand_dims(test_ds.secgs, 1)

    if normalize_ds == True:
        train_ds_mean = train_ds.secgs.mean(axis=(0, 2), keepdims=True)
        train_ds_std = train_ds.secgs.std(axis=(0, 2), keepdims=True)
        train_ds.secgs = (train_ds.secgs - train_ds_mean) / train_ds_std
        val_ds.secgs = (val_ds.secgs - train_ds_mean) / train_ds_std
        test_ds.secgs = (test_ds.secgs - train_ds_mean) / train_ds_std

    # Read word map
    with open(os.path.join(data_folder, 'encoder.pkl'), 'rb') as f:
        token_encoder = pickle.load(f)

    decoder = DecoderWithAttention(attention_dim=attention_dim,
                                   embed_dim=emb_dim,
                                   decoder_dim=decoder_dim,
                                   token_encoder=token_encoder,
                                   encoder_dim=encoder_dim,
                                   layers=layers,
                                   dropout=dropout)

    in_chan = train_ds.secgs.shape[1]
    ecg_length = train_ds.secgs.shape[2]
    encoder = Encoder(num_blocks=encoder_blocks, encoded_ecg_size=encoded_ecg_size,
                      kernel_size=kernel_size, stem_kernel_size=stem_kernel_size, in_chan=in_chan)

    model = Model(encoder, decoder)
    model.to(device)

    print("Encoder and Decoder are initialized")

    # summary(model.encoder, input_size=(in_chan, ecg_length))

    total_params = calculate_total_parameters(model)
    print(f"Total number of parameters: {total_params/1e6:.2f}M")

    optimizer = torch.optim.Adam(
        params=[
            {'params': filter(lambda p: p.requires_grad, encoder.parameters()),
             'lr': encoder_lr,
             'finetune': True},
            {'params': filter(lambda p: p.requires_grad, decoder.parameters()),
             'lr': decoder_lr,
             'finetune': True}
        ]
    )

    model.to(device)

    # Loss function
    criterion = nn.CrossEntropyLoss().to(device)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    # ====== EMBEDDING-ONLY MODE (decoupled) ======
    EXTRACT_ONLY = False  # set True to extract embeddings and exit

    if EXTRACT_ONLY:
        out_dir = os.path.join(os.getcwd(), "embeddings")
        print(f"[Embeddings] Saving to: {out_dir}")

        # Extract for each dataset split
        extract_and_save_embeddings(
            model.encoder, train_loader, device, out_dir, "train")
        extract_and_save_embeddings(
            model.encoder, val_loader,   device, out_dir, "val")
        extract_and_save_embeddings(
            model.encoder, test_loader,  device, out_dir, "test")

        print("[Embeddings] Done. Files at ./embeddings/<split>/batch_XXXXX.pt")
        return
    # ====== END EMBEDDING-ONLY MODE ======

    # Epochs
    epochs_since_improvement = 0
    best_bleu4 = 0
    best_bleu1 = 0
    best_bleu2 = 0
    best_loss = AverageMeter()
    best_rouge1 = {
        'rouge1_precision': 0,
        'rouge1_recall': 0,
        'rouge1_f1_score': 0
    }
    best_meteor = -1
    meteor_str = "0"
    train_losses = []
    val_losses = []
    val_meteor_scores = []
    for epoch in range(epochs):

        # Decay learning rate if there is no improvement for 8 consecutive epochs, and terminate training after 20
        if epochs_since_improvement >= early_stopping_trigger:
            break
        if epochs_since_improvement > 0 and epochs_since_improvement % adjust_learning_rate_after == 0:
            adjust_learning_rate(optimizer, 0.8)

        # One epoch's training
        train_loss = train(train_loader=train_loader,
                           model=model,
                           criterion=criterion,
                           optimizer=optimizer,
                           token_encoder=token_encoder,
                           epoch=epoch,
                           train_teacher_forcing_probability=train_teacher_forcing_probability)

        train_losses.append(train_loss.avg)

        # One epoch's validation
        (recent_bleu4, recent_bleu1, recent_bleu2,
         recent_loss, recent_rouge1, recent_meteor) = validate(val_loader=val_loader,
                                                               model=model,
                                                               criterion=criterion,
                                                               token_encoder=token_encoder,
                                                               teacher_forcing=val_teacher_forcing)

        val_losses.append(recent_loss.avg)
        val_meteor_scores.append(recent_meteor)

        # Check if there was an improvement
        is_best = recent_meteor > best_meteor
        if not is_best:
            epochs_since_improvement += 1
            print("\nEpochs since last improvement: %d\n" %
                  (epochs_since_improvement,))
        else:
            if not is_best:
                epochs_since_improvement += 1
                print("\nEpochs since last improvement: %d\n" %
                      (epochs_since_improvement,))
            else:
                if epoch > 0:
                    os.remove(os.path.join(output_folder, 'checkpoints' ,
                                           'BEST_checkpoint_' + model_name + "_METEOR-" + meteor_str + '.pth.tar'))
                epochs_since_improvement = 0
                best_bleu4 = recent_bleu4
                best_bleu1 = recent_bleu1
                best_bleu2 = recent_bleu2
                best_loss = recent_loss
                best_rouge1 = recent_rouge1
                best_meteor = recent_meteor
                meteor_str = str(round(best_meteor, 3))

        encoder_config_dict = dict(
            num_blocks=encoder_blocks,
            kernel_size=kernel_size,
            stem_kernel_size=stem_kernel_size,
            encoded_ecg_size=encoded_ecg_size,
            in_chan=in_chan,
        )

        decoder_config_dict = dict(
            attention_dim=attention_dim,
            embed_dim=emb_dim,
            decoder_dim=decoder_dim,
            encoder_dim=encoder_dim,
            layers=layers,
            dropout=dropout
        )
        # Save checkpoint
        save_checkpoint(output_folder, model_name, epoch, epochs_since_improvement,
                        model, optimizer, encoder_config_dict, decoder_config_dict, recent_meteor, meteor_str, is_best)

        # if val_teacher_forcing:
        print("Best Validation: \n"
              "BLEU1-Score: {bleu1:.4f}--\t"
              "BLEU2-Score: {bleu2:.4f}--\t"
              "BLEU4-Score: {bleu4:.4f}\n"
              "ROUGE1: P - {rouge1_p:.4f}, R - {rouge1_r:.4f}, F - {rouge1_f:.4f}\n"
              "METEOR-Score: {meteor:.4f}\n"
              'Loss: {loss.val:.3f} ({loss.avg:.3f})\n'.format(bleu1=best_bleu1,
                                                               bleu4=best_bleu4,
                                                               bleu2=best_bleu2,
                                                               rouge1_p=best_rouge1['rouge1_precision'],
                                                               rouge1_r=best_rouge1['rouge1_recall'],
                                                               rouge1_f=best_rouge1['rouge1_f1_score'],
                                                               meteor=best_meteor,
                                                               loss=best_loss))

        if debug_mode:
            break

    best_checkpoint = torch.load(os.path.join(output_folder, 'checkpoints', 'BEST_checkpoint_' +
                                              model_name +
                                              "_METEOR-" +
                                              meteor_str + '.pth.tar'))
    model.load_state_dict(best_checkpoint['model'])

    print("Testing model:")
    test_bleu4, test_bleu1, test_bleu2, test_loss, test_rouge1, test_meteor = validate(val_loader=test_loader,
                                                                                       model=model,
                                                                                       criterion=criterion,
                                                                                       token_encoder=token_encoder,
                                                                                       teacher_forcing=False)

    print("\n"
          "TEST BLEU4-Score: {bleu4:.4f}\n"
          "TEST BLEU1-Score: {bleu1:.4f}\n"
          "TEST BLEU2-Score: {bleu2:.4f}\n"
          "TEST ROUGE1: P - {rouge1_p:.4f}, R - {rouge1_r:.4f}, F - {rouge1_f:.4f}\n"
          "TEST METEOR-Score: {meteor:.4f}\n".format(bleu4=test_bleu4,
                                                     bleu1=test_bleu1,
                                                     bleu2=test_bleu2,
                                                     rouge1_p=test_rouge1['rouge1_precision'],
                                                     rouge1_r=test_rouge1['rouge1_recall'],
                                                     rouge1_f=test_rouge1['rouge1_f1_score'],
                                                     meteor=test_meteor))

    os.rename(os.path.join(output_folder, 'checkpoints', 'BEST_checkpoint_' + model_name +   "_METEOR-" + meteor_str + '.pth.tar'),
              os.path.join(output_folder, 'checkpoints', 'BEST_checkpoint_' + model_name + "_TEST_METEOR-" + str(round(test_meteor, 3)) + '.pth.tar'))

    print("###entire training runtime:###")
    print(time.strftime("%H:%M:%S", time.gmtime((time.time() - global_start))))

    save_results_to_csv(output_folder, epoch, train_losses, val_meteor_scores, test_bleu4, test_bleu1,
                        test_bleu2, test_rouge1, test_meteor)


def train(train_loader, model, criterion, optimizer, token_encoder, epoch,
          train_teacher_forcing_probability):
    """
    Performs one epoch's training.

    :param train_loader: DataLoader for training data
    :param encoder: encoder model
    :param decoder: decoder model
    :param criterion: loss layer
    :param encoder_optimizer: optimizer to update encoder's weights (if fine-tuning)
    :param decoder_optimizer: optimizer to update decoder's weights
    :param epoch: epoch number
    """

    model.train()

    batch_time = AverageMeter()  # forward prop. + back prop. time
    data_time = AverageMeter()  # data loading time
    losses = AverageMeter()  # loss (per word decoded)
    top5accs = AverageMeter()  # top5 accuracy

    start = time.time()

    # Batches
    for i, (batch, caps, caplens) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch} [train]", unit="batch")):
        data_time.update(time.time() - start)
        if sanity_check:
            batch.fill_(1)
        # Move to GPU, if available
        batch = batch.to(device)
        caps = caps.to(device)
        caplens = caplens.to(device)

        # Forward prop.
        teacher_forcing = np.random.choice([True, False], p=[train_teacher_forcing_probability,
                                                             1-train_teacher_forcing_probability])
        scores, caps_sorted, decode_lengths, alphas, sort_ind = model(batch, caps, caplens,
                                                                      teacher_forcing, token_encoder, max_caption_length)

        # Since we decoded starting with <start>, the targets are all words after <start>, up to <end>
        targets = caps_sorted[:, 1:]

        # Remove timesteps that we didn't decode at, or are pads
        # pack_padded_sequence is an easy trick to do this
        scores = pack_padded_sequence(
            scores, decode_lengths, batch_first=True).data
        targets = pack_padded_sequence(
            targets, decode_lengths, batch_first=True).data

        # Calculate loss
        loss = criterion(scores, targets)

        # Add doubly stochastic attention regularization
        loss += alpha_c * ((1. - alphas.sum(dim=1)) ** 2).mean()

        # Back prop.
        optimizer.zero_grad()
        loss.backward()

        # Clip gradients
        if grad_clip is not None:
            clip_gradient(optimizer, grad_clip)

        # Update weights
        optimizer.step()

        # Keep track of metrics
        top5 = accuracy(scores, targets, 5)
        losses.update(loss.item(), sum(decode_lengths))
        top5accs.update(top5, sum(decode_lengths))
        batch_time.update(time.time() - start)

        start = time.time()

        # Update tqdm description periodically (every print_freq batches)
        if i % print_freq == 0:
            tqdm_desc = (
                f"Epoch {epoch} [train] | Batch {i}/{len(train_loader)} | "
                f"Loss {losses.val:.4f} ({losses.avg:.4f}) | Top5 {top5accs.val:.3f} ({top5accs.avg:.3f})"
            )
            try:
                tqdm.write(tqdm_desc)
            except Exception:
                print(tqdm_desc)

    return losses


@torch.inference_mode()
def validate(val_loader, model, criterion, token_encoder, teacher_forcing):
    """
    Performs one epoch's validation.

    :param val_loader: DataLoader for validation data.
    :param encoder: encoder model
    :param decoder: decoder model
    :param criterion: loss layer
    :return: BLEU-4 score
    """
    model.eval()  # eval mode (no dropout or batchnorm)

    batch_time = AverageMeter()
    losses = AverageMeter()
    top5accs = AverageMeter()

    start = time.time()

    references = list()  # references (true captions) for calculating BLEU-4 score
    hypotheses = list()  # hypotheses (predictions)

    with torch.inference_mode():
        # Batches
        for i, (batch, caps, caplens) in enumerate(tqdm(val_loader, desc="Validation", unit="batch")):
            if sanity_check:
                batch = torch.ones((len(caps), 7663))  # for sanity check
            # Move to device, if available
            batch = batch.to(device)
            caps = caps.to(device)
            caplens = caplens.to(device)

            # Forward prop.
            scores, caps_sorted, decode_lengths, alphas, sort_ind = model(batch, caps, caplens, teacher_forcing,
                                                                          token_encoder, max_caption_length)

            # Since we decoded starting with <start>, the targets are all words after <start>, up to <end>
            targets = caps_sorted[:, 1:]

            # Remove timesteps that we didn't decode at, or are pads
            # pack_padded_sequence is an easy trick to do this
            scores_copy = scores.clone()
            scores = pack_padded_sequence(
                scores, decode_lengths, batch_first=True).data
            targets = pack_padded_sequence(
                targets, decode_lengths, batch_first=True).data

            # Calculate loss
            loss = criterion(scores, targets)

            # Add doubly stochastic attention regularization
            loss += alpha_c * ((1. - alphas.sum(dim=1)) ** 2).mean()

            # Keep track of metrics
            losses.update(loss.item(), sum(decode_lengths))
            top5 = accuracy(scores, targets, 5)
            top5accs.update(top5, sum(decode_lengths))
            batch_time.update(time.time() - start)

            start = time.time()

            if i % print_freq == 0:
                tqdm_desc = (
                    f"Validation | Batch {i}/{len(val_loader)} | "
                    f"Loss {losses.val:.4f} ({losses.avg:.4f}) | Top5 {top5accs.val:.3f} ({top5accs.avg:.3f})"
                )
                try:
                    tqdm.write(tqdm_desc)
                except Exception:
                    print(tqdm_desc)

            # References
            for j in range(caps_sorted.shape[0]):
                img_caps = caps_sorted[j].tolist()
                references.append(img_caps)

            # Hypotheses
            _, preds = torch.max(scores_copy, dim=2)
            preds = preds.tolist()
            temp_preds = list()
            for j, p in enumerate(preds):
                temp_preds.append(preds[j][:decode_lengths[j]])  # remove pads
            preds = temp_preds
            hypotheses.extend(preds)

            assert len(references) == len(hypotheses)

            if debug_mode:
                break

        hypotheses = [token_encoder.decode(
            hypothesis, skip_special_tokens=True) for hypothesis in hypotheses]

        for i, reference in enumerate(references):
            references[i] = [token_encoder.decode(
                reference, skip_special_tokens=True)]
        # Calculate BLEU, ROUGE and METEOR scores
        tokenized_hypotheses = word_tokenize_caption_list(hypotheses)
        tokenized_references = [word_tokenize_caption_list(
            reference) for reference in references]
        pd.DataFrame({'hypotheses': tokenized_hypotheses, 'references': tokenized_references}
                     ).to_csv(os.path.join(output_folder, "tokenized_reports.csv"))

        print("predictions example:")
        print(tokenized_hypotheses[0:5])
        if not teacher_forcing:
            with open('lstm_tokenized_hypotheses.pkl', 'wb') as f:
                pickle.dump(tokenized_hypotheses, f)
        print("references:")
        print(tokenized_references[0:5])
        smoothing_function = SmoothingFunction().method2
        if not teacher_forcing:
            with open('lstm_tokenized_references.pkl', 'wb') as f:
                pickle.dump(tokenized_references, f)
        bleu4 = corpus_bleu(tokenized_references, tokenized_hypotheses,
                            smoothing_function=smoothing_function)
        bleu1 = corpus_bleu(tokenized_references, tokenized_hypotheses, weights=[1, 0, 0, 0],
                            smoothing_function=smoothing_function)
        bleu2 = corpus_bleu(tokenized_references, tokenized_hypotheses, weights=[0.5, 0.5, 0, 0],
                            smoothing_function=smoothing_function)

        rouge1 = evaluate_rouge_1(tokenized_references, tokenized_hypotheses)
        meteor = mean(meteor_score(cur_reference, cur_hypothesis) for cur_reference, cur_hypothesis
                      in zip(tokenized_references, tokenized_hypotheses))

        print(
            '\n * LOSS - {loss.avg:.3f}, TOP-5 ACCURACY - {top5.avg:.3f}, BLEU-1 - {bleu1}, BLEU-2 - {bleu2}, BLEU-4 - {bleu4}, '
            'ROUGE1: P - {rouge1_p:.4f}, R - {rouge1_r:.4f}, F - {rouge1_f:.4f} METEOR - {meteor:.4f}\n'.format(
                loss=losses,
                top5=top5accs,
                bleu1=bleu1,
                bleu2=bleu2,
                bleu4=bleu4,
                rouge1_p=rouge1['rouge1_precision'],
                rouge1_r=rouge1['rouge1_recall'],
                rouge1_f=rouge1['rouge1_f1_score'],
                meteor=meteor))

    return bleu4, bleu1, bleu2, losses, rouge1, meteor


if __name__ == '__main__':
    main()
