"""
MLP — Configuration-Driven Image Classification on Cats vs Dogs (64x64).

Architecture: Pure feedforward MLP (no Conv2d, no attention).
All experiments are controlled by a configuration dictionary, enabling
sequential runs by simply toggling parameters.

Task Breakdown:
  Task 1: Imports & Global Constants
  Task 2: Parameterized Data Pipeline
  Task 3: Dynamic Funnel MLP Model
  Task 4: Optimizer & Learning Rate Scheduler
  Task 5: Training & Validation Loops
  Task 6: Metrics Computation (per-class recall focus)
  Task 7: Experiment Runner
  Task 8: Diagnostic Visualization
  Task 9: Main Entry Point & Experiment Orchestration
"""

# ===========================================================================
# Task 1: Imports & Global Constants
# ===========================================================================
# torch            — core tensor operations & neural network building blocks
# torchvision      — ImageFolder dataset, v2 transforms (ToImage, Resize, etc.)
# sklearn.metrics  — accuracy_score, roc_auc_score, recall_score,
#                    classification_report
# matplotlib       — diagnostic plots
# numpy            — numerical arrays for metric storage & bar chart positions

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms.v2 as v2
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    recall_score,
    classification_report,
)
import numpy as np

# ImageNet normalization constants — used across all transform pipelines.
# For grayscale (1-channel) we use only the first value of each tuple.
IMAGENET_MEAN_RGB = (0.485, 0.456, 0.406)
IMAGENET_STD_RGB  = (0.229, 0.224, 0.225)
IMAGENET_MEAN_GRAY = (0.485,)   # single-channel mean
IMAGENET_STD_GRAY  = (0.229,)   # single-channel std

# Fixed spatial resolution for all experiments.
IMG_SIZE = 64


# ===========================================================================
# Task 2: Parameterized Data Pipeline
# ===========================================================================
# Builds train & validation DataLoaders from a config dictionary.
#
# Config keys used:
#   data_root   (str)  — path to the extracted dogs-vs-cat-small folder
#   batch_size  (int)  — samples per batch
#   grayscale   (bool) — if True, 1-channel images; if False, 3-channel RGB
#
# Training pipeline:  ToImage → channel_transform → Resize(64) →
#                      RandomHorizontalFlip → RandomAffine →
#                      ToDtype(float32) → Normalize
# Validation pipeline: ToImage → channel_transform → Resize(64) →
#                      ToDtype(float32) → Normalize  (no augmentation)
#
# num_workers=0 avoids macOS spawn-multiprocessing crashes.
# For Linux/Windows with more CPU cores, increase to 2-4 for speed.


def get_dataloaders(config):
    """Build train & val DataLoaders from a configuration dictionary.

    Parameters
    ----------
    config : dict
        Must contain keys: data_root, batch_size, grayscale.

    Returns
    -------
    train_loader : DataLoader — shuffled, with spatial augmentations
    val_loader   : DataLoader — deterministic, no augmentation
    class_names  : list[str] — class labels from ImageFolder (e.g. ['cats','dogs'])
    """
    data_root = config["data_root"]
    batch_size = config["batch_size"]

    # ---- Choose channel count & matching normalization stats ----
    if config["grayscale"]:
        # Convert RGB PIL → single-channel grayscale tensor
        channel_transform = v2.Grayscale(num_output_channels=1)
        norm_mean = IMAGENET_MEAN_GRAY
        norm_std  = IMAGENET_STD_GRAY
    else:
        # Keep 3-channel RGB (identity = no-op)
        channel_transform = v2.Identity()
        norm_mean = IMAGENET_MEAN_RGB
        norm_std  = IMAGENET_STD_RGB

    # ---- Validation transforms (deterministic, no augmentation) ----
    # v2.ToImage() converts PIL Image → uint8 Tensor [0, 255]
    # v2.Resize ensures every image is exactly IMG_SIZE × IMG_SIZE
    # v2.ToDtype(float32, scale=True) casts to float and divides by 255
    # v2.Normalize standardizes to zero-mean unit-variance per channel
    val_transforms = v2.Compose([
        v2.ToImage(),
        channel_transform,
        v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=norm_mean, std=norm_std),
    ])

    # ---- Training transforms (validation + spatial augmentation) ----
    # RandomHorizontalFlip(p=0.5): dogs/cats stay valid when mirrored
    # RandomAffine(translate=0.1): shifts up to 10% for translation invariance
    # Augmentations run BEFORE Normalize so stats stay consistent
    train_transforms = v2.Compose([
        v2.ToImage(),
        channel_transform,
        v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=norm_mean, std=norm_std),
    ])

    # ---- ImageFolder datasets ----
    # Expects: data_root/train/{cats,dogs}/ and data_root/validation/{cats,dogs}/
    train_dataset = torchvision.datasets.ImageFolder(
        root=f"{data_root}/train", transform=train_transforms,
    )
    val_dataset = torchvision.datasets.ImageFolder(
        root=f"{data_root}/validation", transform=val_transforms,
    )
    class_names = list(train_dataset.class_to_idx.keys())

    # ---- DataLoaders ----
    # shuffle=True for training ensures stochastic mini-batches
    # shuffle=False for validation gives deterministic evaluation order
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=0,
    )

    return train_loader, val_loader, class_names


# ===========================================================================
# Task 3: Dynamic Funnel MLP Model
# ===========================================================================
# Pure feedforward architecture — NO Conv2d, NO attention.
#
# Input:  (B, C, 64, 64)  where C = 3 (RGB) or 1 (grayscale)
#         ↓ torch.flatten(start_dim=1)
#         (B, C × 64 × 64) = (B, 12288) for RGB, (B, 4096) for grayscale
#
# Funnel: in_features → 2048 → 512 → 128 → 2 (raw logits)
#
# Every hidden block follows the same pattern:
#   Linear → LayerNorm → GELU → Dropout
#
# LayerNorm: normalizes over the feature dimension, stabilizes training
#            in deep MLPs by preventing internal covariate shift
# GELU:      smooth approximation of ReLU; better gradient flow than ReLU
#            for negative inputs (non-zero gradient for x < 0)
# Dropout:   0.4 on the 512 and 128 layers where overfitting risk is highest
#            0.0 on the 2048 layer (too many params to overfit on 2000 samples)
#
# The head outputs raw (unnormalized) logits — compatible with
# nn.CrossEntropyLoss which applies softmax internally.


class PureMLP(nn.Module):
    """Funnel MLP: in_features → 2048 → 512 → 128 → 2 logits.

    Parameters
    ----------
    in_channels : int, default 3
        Number of input channels (3 for RGB, 1 for grayscale).
    dropout_2048, dropout_512, dropout_128 : float
        Dropout probability for each hidden block.
    """

    def __init__(self, in_channels=3, dropout_2048=0.0,
                 dropout_512=0.4, dropout_128=0.4):
        super().__init__()

        # Dynamic input size: C × H × W
        in_features = in_channels * IMG_SIZE * IMG_SIZE

        # Block 1: in_features → 2048
        # Largest layer — 26M of the ~26.3M total params live here
        self.block1 = nn.Sequential(
            nn.Linear(in_features, 2048),
            nn.LayerNorm(2048),          # normalize across 2048-d feature vector
            nn.GELU(),                    # smooth non-linearity
            nn.Dropout(dropout_2048),     # 0.0 by default (too wide to overfit)
        )

        # Block 2: 2048 → 512
        self.block2 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout_512),      # 0.4 default — regularize the bottleneck
        )

        # Block 3: 512 → 128
        self.block3 = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_128),      # 0.4 default — regularize before head
        )

        # Output head: 128 → 2 (raw logits for cats / dogs)
        self.head = nn.Linear(128, 2)

    def forward(self, x):
        """Forward pass.

        Args:
            x: (B, C, 64, 64) float tensor

        Returns:
            (B, 2) raw logits tensor
        """
        # Flatten spatial dimensions, preserve batch: (B, C, H, W) → (B, C*H*W)
        x = torch.flatten(x, start_dim=1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.head(x)        # raw logits — no softmax
        return x


def init_weights(model):
    """Apply Kaiming Normal initialization to all Linear layers.

    Kaiming (He) initialization preserves activation variance through
    ReLU-like activations.  GELU is a smooth ReLU approximation, so
    nonlinearity='relu' uses the correct gain factor of √2.

    Biases are zeroed — LayerNorm already provides the shift term.
    """
    for m in model.modules():
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)


# ===========================================================================
# Task 4: Optimizer & Learning Rate Scheduler
# ===========================================================================
# AdamW: decouples weight decay from the adaptive learning rate, providing
#   better generalization than Adam with L2 regularization.
#   lr=1e-3, weight_decay=1e-2 are standard starting points for MLPs.
#
# LR Schedule: Linear warmup (5 epochs) → Cosine annealing (remaining epochs)
#   Warmup:    LR rises from 0.1× base → 1.0× base over 5 epochs.
#              This prevents large, unstable gradient updates to randomly
#              initialized weights in early batches.
#   Cosine:    LR decays smoothly from base → ~0 following a half-cosine
#              curve.  This allows the optimizer to settle into a flat
#              minimum without the abrupt drops of step-based decay.
#   SequentialLR chains them: warmup for epochs 1-5, cosine for 6-50.


def build_optimizer_and_scheduler(model, num_epochs=50, warmup_epochs=5):
    """Create AdamW optimizer and warmup→cosine LR scheduler.

    Parameters
    ----------
    model : nn.Module
    num_epochs : int — total training epochs
    warmup_epochs : int — number of linear warmup epochs

    Returns
    -------
    optimizer : torch.optim.AdamW
    scheduler : torch.optim.lr_scheduler.SequentialLR
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,            # peak learning rate after warmup
        weight_decay=1e-2,  # decoupled weight decay
    )

    # Phase 1: linear warmup — LR grows from 0.1× → 1.0× base
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,          # begin at 10% of base LR
        total_iters=warmup_epochs, # reach base LR after 5 epochs
    )

    # Phase 2: cosine annealing — LR decays from base → ~0
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=num_epochs - warmup_epochs,  # length of cosine phase
    )

    # Chain them: switch from warmup → cosine at epoch 5
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],   # switch point
    )

    return optimizer, scheduler


# ===========================================================================
# Task 5: Training & Validation Loops
# ===========================================================================
# Training loop:  model.train(), iterate loader, forward → loss → backward → step
# Validation loop: model.eval(), torch.no_grad(), collect logits & labels
#
# Design decision — why no MixUp in this version:
#   MixUp creates virtual training samples λ·xᵢ + (1-λ)·xⱼ.  While this
#   improves calibration, our experiments focus on diagnosing and fixing
#   the cats-vs-dogs class imbalance.  Class-weighted loss is a more direct
#   intervention for that specific problem.


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Run a single training epoch.

    Parameters
    ----------
    model : nn.Module
    loader : DataLoader — training set (shuffled)
    criterion : loss function (CrossEntropyLoss, possibly weighted)
    optimizer : torch.optim optimizer
    device : torch.device

    Returns
    -------
    float — average loss over the entire epoch
    """
    model.train()            # enable dropout, batch norm if present
    running_loss = 0.0

    for images, labels in loader:
        # Move data to target device (CPU or GPU)
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()                # clear previous gradients
        logits = model(images)               # forward pass → (B, 2)
        loss = criterion(logits, labels)     # compute cross-entropy
        loss.backward()                      # backpropagate
        optimizer.step()                     # update weights

        # Accumulate loss, weighted by batch size for correct averaging
        running_loss += loss.item() * images.size(0)

    # Return dataset-size-normalized average loss
    return running_loss / len(loader.dataset)


@torch.no_grad()   # disables gradient tracking for efficiency
def validate_epoch(model, loader, criterion, device):
    """Evaluate model on the validation set.

    Parameters
    ----------
    model : nn.Module
    loader : DataLoader — validation set (not shuffled)
    criterion : loss function
    device : torch.device

    Returns
    -------
    val_loss    : float — average validation loss
    all_logits  : Tensor (N, 2) — raw (unnormalized) logits for all samples
    all_labels  : Tensor (N,)  — integer ground-truth labels for all samples
    """
    model.eval()             # disable dropout
    all_logits = []
    all_labels = []
    running_loss = 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)               # forward pass

        # Accumulate loss
        running_loss += criterion(logits, labels).item() * images.size(0)

        # Store logits and labels on CPU for sklearn metrics
        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    val_loss = running_loss / len(loader.dataset)

    # Concatenate all batches into single tensors
    all_logits = torch.cat(all_logits)   # shape: (N, 2)
    all_labels = torch.cat(all_labels)   # shape: (N,)

    return val_loss, all_logits, all_labels


# ===========================================================================
# Task 6: Metrics Computation
# ===========================================================================
# Computes overall metrics (accuracy, ROC-AUC) AND per-class recall.
#
# Per-class recall is the key diagnostic for the "cats bias" problem:
#   recall_cats = TP_cats / (TP_cats + FN_cats)
#   recall_dogs = TP_dogs / (TP_dogs + FN_dogs)
#
# If the model defaults to predicting "cat" when uncertain, dogs recall
# will be much lower than cats recall — even if overall accuracy looks OK.
#
# recall_score(..., average=None) returns np.array([recall_class0, recall_class1])
# which gives us independent per-class numbers.


def compute_metrics(all_logits, all_labels):
    """Compute accuracy, ROC-AUC, and per-class recall from raw logits.

    Parameters
    ----------
    all_logits : Tensor (N, 2) — raw output from model
    all_labels : Tensor (N,)  — integer ground-truth labels

    Returns
    -------
    dict with keys:
        acc          — float, overall accuracy
        roc_auc      — float, area under ROC curve (positive class = dogs)
        recall_cats  — float, recall for class 0 (cats)
        recall_dogs  — float, recall for class 1 (dogs)
        y_true       — np.ndarray, ground-truth labels
        y_pred       — np.ndarray, predicted labels
    """
    # Softmax converts raw logits → probabilities: (N, 2), rows sum to 1
    probs = torch.softmax(all_logits, dim=1)

    y_true = all_labels.numpy()                        # ground truth
    y_pred = probs.argmax(dim=1).numpy()               # predicted class
    pos_probs = probs[:, 1].numpy()                    # P(dog) for ROC

    # Per-class recall — the core diagnostic for class imbalance
    # average=None → array([recall_cats, recall_dogs])
    per_class_recall = recall_score(y_true, y_pred, average=None)

    return {
        "acc":          accuracy_score(y_true, y_pred),
        "roc_auc":      roc_auc_score(y_true, pos_probs),
        "recall_cats":  float(per_class_recall[0]),    # class 0 = cats
        "recall_dogs":  float(per_class_recall[1]),    # class 1 = dogs
        "y_true":       y_true,
        "y_pred":       y_pred,
    }


# ===========================================================================
# Task 7: Experiment Runner
# ===========================================================================
# Orchestrates a full 50-epoch training run for a single configuration.
#
# Handles:
#   - Conditional class-weighted loss (config['use_class_weights'])
#   - Per-epoch train → validate → metrics pipeline
#   - Periodic classification_report printing
#   - Best-model checkpointing by ROC-AUC
#   - Returns complete history dict for later visualization
#
# Class weights: when enabled, the loss for dogs (class 1) is multiplied
# by 1.5.  This penalizes false-negative dogs more heavily, pushing the
# decision boundary away from the "always predict cat" default.


def run_experiment(config, model, train_loader, val_loader, device,
                   class_names=None):
    """Run a full training experiment and return per-epoch history.

    Parameters
    ----------
    config : dict
        Must contain keys: name, use_class_weights, num_epochs.
    model : nn.Module — freshly initialized PureMLP
    train_loader, val_loader : DataLoader
    device : torch.device
    class_names : list[str] or None — for classification_report labels

    Returns
    -------
    history : dict with keys:
        name, train_loss, val_loss, val_acc, val_roc_auc,
        recall_cats, recall_dogs, lr
    """
    num_epochs = config.get("num_epochs", 50)

    # ---- Loss function ----
    # Task 2.1: conditionally apply class weights
    if config["use_class_weights"]:
        # Weight dogs (class 1) 1.5× more than cats (class 0).
        # This directly counteracts the model's tendency to default to "cat".
        weight = torch.tensor([1.0, 1.5], device=device)
        criterion = nn.CrossEntropyLoss(weight=weight)
    else:
        criterion = nn.CrossEntropyLoss()

    # ---- Optimizer & scheduler ----
    optimizer, scheduler = build_optimizer_and_scheduler(model, num_epochs)

    # ---- History container ----
    # Stores per-epoch metrics for diagnostic plotting
    history = {
        "name":         config["name"],
        "train_loss":   [],
        "val_loss":     [],
        "val_acc":      [],
        "val_roc_auc":  [],
        "recall_cats":  [],     # Task 2.2: per-class recall tracking
        "recall_dogs":  [],
        "lr":           [],
    }
    best_roc_auc = 0.0

    # ---- Core training loop ----
    for epoch in range(1, num_epochs + 1):
        # --- Phase 1: Training ---
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
        )

        # --- Phase 2: Validation ---
        val_loss, all_logits, all_labels = validate_epoch(
            model, val_loader, criterion, device,
        )

        # --- Phase 3: Metrics ---
        metrics = compute_metrics(all_logits, all_labels)

        # --- Phase 4: LR step ---
        # Step the scheduler AFTER the epoch (standard practice)
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        # --- Store history ---
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(metrics["acc"])
        history["val_roc_auc"].append(metrics["roc_auc"])
        history["recall_cats"].append(metrics["recall_cats"])
        history["recall_dogs"].append(metrics["recall_dogs"])
        history["lr"].append(current_lr)

        # --- Console output ---
        # One compact line per epoch showing all key metrics
        print(
            f"[{config['name']}] Epoch {epoch:3d}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Acc: {metrics['acc']:.4f} | AUC: {metrics['roc_auc']:.4f} | "
            f"R-cat: {metrics['recall_cats']:.3f} | "
            f"R-dog: {metrics['recall_dogs']:.3f} | "
            f"LR: {current_lr:.6f}"
        )

        # --- Detailed classification report every 5 epochs ---
        # Helps detect if the model collapses to predicting a single class
        if (epoch % 5 == 0 or epoch == 1) and class_names is not None:
            print("\n" + classification_report(
                metrics["y_true"], metrics["y_pred"],
                target_names=class_names,
            ))

        # --- Checkpoint: save model if this is the best ROC-AUC so far ---
        if metrics["roc_auc"] > best_roc_auc:
            best_roc_auc = metrics["roc_auc"]
            torch.save(
                model.state_dict(),
                f"best_{config['name'].lower()}.pth",
            )

    # Final summary for this experiment
    print(f"[{config['name']}] Best ROC-AUC: {best_roc_auc:.4f}\n")
    return history


# ===========================================================================
# Task 8: Diagnostic Visualization
# ===========================================================================
# Generates a 6-panel matplotlib dashboard comparing up to 3 experiments.
#
# Panel layout (2 rows × 3 columns):
#   [0,0] Train & Validation Loss       — detects overfitting (train ↓, val ↑)
#   [0,1] Validation Accuracy & AUC     — overall performance trends
#   [0,2] Cats Recall (class 0)         — is the model ignoring cats?
#   [1,0] Dogs Recall (class 1)         — is the model ignoring dogs?
#   [1,1] Learning Rate Schedule        — confirms warmup + cosine decay
#   [1,2] Bar Chart: Peak AUC & Final    — side-by-side comparison of all
#          Per-Class Recall               three experiments
#
# Colours: tab10 palette (blue, orange, green) — colorblind-friendly


def plot_diagnostics(histories, save_path="training_diagnostics.png"):
    """Generate 6-panel diagnostic dashboard comparing experiments.

    Parameters
    ----------
    histories : list[dict] — one history dict per experiment (from run_experiment)
    save_path : str — file path for the output PNG
    """
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c"]  # tab10: blue, orange, green
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # ---- Panel [0,0]: Train & Validation Loss ----
    # Overfitting sign: train loss keeps dropping while val loss rises
    ax = axes[0, 0]
    for i, h in enumerate(histories):
        c = colours[i % len(colours)]
        epochs = range(1, len(h["train_loss"]) + 1)
        ax.plot(epochs, h["train_loss"], color=c, linestyle="--", alpha=0.6,
                label=f"{h['name']} Train")
        ax.plot(epochs, h["val_loss"], color=c, linestyle="-",
                label=f"{h['name']} Val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Train & Validation Loss")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

    # ---- Panel [0,1]: Validation Accuracy & ROC-AUC ----
    # AUC is often more reliable than accuracy for imbalanced datasets
    ax = axes[0, 1]
    for i, h in enumerate(histories):
        c = colours[i % len(colours)]
        epochs = range(1, len(h["val_acc"]) + 1)
        ax.plot(epochs, h["val_acc"], color=c, linestyle="--", alpha=0.6,
                label=f"{h['name']} Acc")
        ax.plot(epochs, h["val_roc_auc"], color=c, linestyle="-",
                label=f"{h['name']} AUC")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_title("Validation Accuracy & ROC-AUC")
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.3)

    # ---- Panel [0,2]: Cats Recall (class 0) ----
    # High cats recall + low dogs recall = "cats bias"
    ax = axes[0, 2]
    for i, h in enumerate(histories):
        c = colours[i % len(colours)]
        epochs = range(1, len(h["recall_cats"]) + 1)
        ax.plot(epochs, h["recall_cats"], color=c, linewidth=1.5,
                label=h["name"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Recall")
    ax.set_title("Cats Recall (class 0) — higher = biased toward cats")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    # ---- Panel [1,0]: Dogs Recall (class 1) ----
    # Low dogs recall = model avoids predicting "dog" when uncertain
    ax = axes[1, 0]
    for i, h in enumerate(histories):
        c = colours[i % len(colours)]
        epochs = range(1, len(h["recall_dogs"]) + 1)
        ax.plot(epochs, h["recall_dogs"], color=c, linewidth=1.5,
                label=h["name"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Recall")
    ax.set_title("Dogs Recall (class 1) — lower = biased toward cats")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1)

    # ---- Panel [1,1]: Learning Rate Schedule ----
    # Should show: rapid rise (warmup) → smooth decay (cosine)
    ax = axes[1, 1]
    for i, h in enumerate(histories):
        c = colours[i % len(colours)]
        epochs = range(1, len(h["lr"]) + 1)
        ax.plot(epochs, h["lr"], color=c, label=h["name"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ---- Panel [1,2]: Bar Chart — Peak AUC & Final Per-Class Recall ----
    # Side-by-side comparison: which config had the best balance?
    ax = axes[1, 2]
    names = [h["name"] for h in histories]
    x = np.arange(len(names))
    width = 0.25   # bar width — three bars per group

    peaks_auc = [max(h["val_roc_auc"]) for h in histories]
    final_cats = [h["recall_cats"][-1] for h in histories]
    final_dogs = [h["recall_dogs"][-1] for h in histories]

    bars_auc = ax.bar(x - width, peaks_auc, width, color="#1f77b4",
                      edgecolor="white", label="Peak AUC")
    bars_cat = ax.bar(x, final_cats, width, color="#ff7f0e",
                      edgecolor="white", label="Final R-cat")
    bars_dog = ax.bar(x + width, final_dogs, width, color="#2ca02c",
                      edgecolor="white", label="Final R-dog")

    # Annotate bar tops with values
    for bar in bars_auc:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
    for bar in bars_cat:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)
    for bar in bars_dog:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.10)   # leave room for value annotations
    ax.set_title("Peak AUC & Final Per-Class Recall")
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, axis="y")

    # ---- Finalize & save ----
    plt.suptitle("MLP Training Diagnostics — Cats vs Dogs (64x64)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Diagnostic dashboard saved to {save_path}")


# ===========================================================================
# Task 9: Main Entry Point & Experiment Orchestration
# ===========================================================================
# Defines the experiment grid and runs each configuration sequentially.
#
# Three experiments (50 epochs each):
#
#   Baseline_Control:  RGB images, no class weights
#     → Measures the natural "cats bias" of an unregularized MLP
#
#   Class_Weighted:    RGB images, dogs weighted 1.5× in the loss
#     → Tests whether asymmetric loss penalties can fix the bias
#
#   Grayscale_Only:    1-channel images, no class weights
#     → Tests whether removing color hurts more than removing bias
#       (hypothesis: color is critical at 64×64 resolution)
#
# After all experiments complete:
#   1. Print a formatted comparison table
#   2. Generate the 6-panel diagnostic dashboard

if __name__ == '__main__':
    # ---- Device selection ----
    # Uses GPU (CUDA) if available, otherwise falls back to CPU
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}\n")

    # ---- Experiment grid ----
    # Each dict entry defines one experiment with a unique parameter combo.
    # The same code path handles all three — only these toggles change.
    experiments = {
        "Baseline_Control": {
            "name":              "Baseline_Control",
            "grayscale":         False,   # 3-channel RGB
            "use_class_weights": False,   # standard CrossEntropyLoss
        },
        "Class_Weighted": {
            "name":              "Class_Weighted",
            "grayscale":         False,   # 3-channel RGB
            "use_class_weights": True,    # dogs get 1.5× loss weight
        },
        "Grayscale_Only": {
            "name":              "Grayscale_Only",
            "grayscale":         True,    # 1-channel grayscale
            "use_class_weights": False,   # standard CrossEntropyLoss
        },
    }

    all_histories = []   # collects history dicts for final comparison

    # ---- Run each experiment sequentially ----
    for exp_key, config in experiments.items():
        print("=" * 60)
        print(f"Running: {exp_key}")
        print(f"  Grayscale: {config['grayscale']}, "
              f"Class Weights: {config['use_class_weights']}")
        print("=" * 60)

        # Inject runtime config — not part of the experiment definition
        config["data_root"] = "dogs-vs-cat-small"
        config["batch_size"] = 32
        config["num_epochs"] = 50

        # --- Build data pipeline (Task 2) ---
        train_loader, val_loader, class_names = get_dataloaders(config)
        print(f"Train samples: {len(train_loader.dataset)}")
        print(f"Val samples:   {len(val_loader.dataset)}")
        print(f"Class mapping: {class_names}\n")

        # --- Build model (Task 3) ---
        # in_channels = 1 for grayscale, 3 for RGB
        in_channels = 1 if config["grayscale"] else 3
        model = PureMLP(in_channels=in_channels).to(DEVICE)
        init_weights(model)
        print(f"In channels: {in_channels} | "
              f"Params: {sum(p.numel() for p in model.parameters()):,}\n")

        # --- Run training (Tasks 4-7) ---
        history = run_experiment(
            config=config,
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=DEVICE,
            class_names=class_names,
        )
        all_histories.append(history)

    # ---- Final comparison table ----
    # Prints a side-by-side summary of all experiments
    print("\n" + "=" * 70)
    print("Final Comparison")
    print("=" * 70)
    header = (f"{'Experiment':<20} {'Peak AUC':>10} {'Final Acc':>10} "
              f"{'R-cat':>8} {'R-dog':>8} {'Delta Recall':>12}")
    print(header)
    print("-" * 70)
    for h in all_histories:
        peak_auc = max(h["val_roc_auc"])      # best epoch AUC
        final_acc = h["val_acc"][-1]           # last-epoch accuracy
        r_cat = h["recall_cats"][-1]           # final cats recall
        r_dog = h["recall_dogs"][-1]           # final dogs recall
        delta = r_dog - r_cat                  # negative = cats bias
        print(f"{h['name']:<20} {peak_auc:>10.4f} {final_acc:>10.4f} "
              f"{r_cat:>8.3f} {r_dog:>8.3f} {delta:>+12.3f}")

    # ---- Diagnostic dashboard (Task 8) ----
    plot_diagnostics(all_histories)
    print("\nAll experiments complete.")
