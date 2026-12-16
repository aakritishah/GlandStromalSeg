"""Lightweight U-Net (32/64/128 channels) for gland-stroma segmentation.

Train:
    python unet.py --train_dir data/train_20x --test_dir data/test_quadrants --out runs/unet
Predict with a saved model:
    python unet.py --test_dir data/test_quadrants --out runs/unet --checkpoint runs/unet/best_model.pth
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# --- Simple U-Net ---
class SimpleUNet(nn.Module):
    def __init__(self):
        super().__init__()

        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True)
            )

        self.enc1 = conv_block(3, 32)
        self.enc2 = conv_block(32, 64)
        self.enc3 = conv_block(64, 128)

        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dec2 = conv_block(128 + 64, 64)
        self.dec1 = conv_block(64 + 32, 32)
        self.final = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up(e3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up(d2), e1], dim=1))
        return self.final(d1)


# --- Dice Loss ---
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        intersection = (inputs * targets).sum()
        return 1 - (2 * intersection + self.smooth) / (inputs.sum() + targets.sum() + self.smooth)


# --- Dice Score ---
def dice_score(preds, targets, smooth=1e-6):
    preds = preds.view(-1)
    targets = targets.view(-1)
    intersection = (preds * targets).sum()
    return (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)


# --- Dataset ---
class SimpleDataset(Dataset):
    def __init__(self, samples, augment=False):
        self.samples = samples
        self.augment = augment
        self.base_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.augment:
            if random.random() < 0.5:
                img = transforms.functional.hflip(img)
                mask = transforms.functional.hflip(mask)
            if random.random() < 0.5:
                img = transforms.functional.vflip(img)
                mask = transforms.functional.vflip(mask)
            angle = random.uniform(-15, 15)
            img = transforms.functional.rotate(img, angle)
            mask = transforms.functional.rotate(mask, angle)

        img = self.base_transform(img)
        mask = self.base_transform(mask)
        mask = (mask > 0.5).float()

        return img, mask


def predict_on_test_set(model, device, test_dir, save_dir, input_size):
    """Segment the 1000x1000 quadrants, stitch them to 2000x2000, and score each patch.

    Expects test_dir/<cancer|non-cancer>/<patch>_q0..q3/ (see splitting_2000_patches.py).
    """
    transform = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor()
    ])
    positions = {"q0": (0, 0), "q1": (0, 1000), "q2": (1000, 0), "q3": (1000, 1000)}
    model.eval()

    for label in ["cancer", "non-cancer"]:
        label_dir = os.path.join(test_dir, label)
        out_dir = os.path.join(save_dir, "test_predictions", label)
        os.makedirs(out_dir, exist_ok=True)

        groups = {}
        for folder in sorted(os.listdir(label_dir)):
            folder_path = os.path.join(label_dir, folder)
            base, _, quad = folder.rpartition("_")
            if not os.path.isdir(folder_path) or quad not in positions:
                continue
            img_path, mask_path = None, None
            for name in os.listdir(folder_path):
                if name.endswith(".png"):
                    if "epithelium_mask" in name.lower():
                        mask_path = os.path.join(folder_path, name)
                    else:
                        img_path = os.path.join(folder_path, name)
            if img_path and mask_path:
                groups.setdefault(base, {})[quad] = (img_path, mask_path)

        scores = []
        for base, quads in sorted(groups.items()):
            if len(quads) != 4:
                print(f"[{label}] skipping {base}: missing quadrants")
                continue
            pred_full = torch.zeros(1, 2000, 2000)
            gt_full = torch.zeros(1, 2000, 2000)
            for quad, (img_path, mask_path) in quads.items():
                row, col = positions[quad]
                img = transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(device)
                with torch.no_grad():
                    pred = (torch.sigmoid(model(img)) > 0.5).float()
                pred = F.interpolate(pred, size=(1000, 1000), mode="nearest").squeeze(0).cpu()
                gt = (transforms.ToTensor()(Image.open(mask_path).convert("L")) > 0.5).float()
                pred_full[:, row:row + 1000, col:col + 1000] = pred
                gt_full[:, row:row + 1000, col:col + 1000] = gt

            scores.append(dice_score(pred_full, gt_full).item())
            print(f"[{label}] {base}: Dice {scores[-1]:.4f}")
            mask = (pred_full[0].numpy() * 255).astype(np.uint8)
            Image.fromarray(mask).save(os.path.join(out_dir, f"{base}.png"))

        if scores:
            print(f"[{label}] mean Dice {np.mean(scores):.4f} +/- {np.std(scores, ddof=1) if len(scores) > 1 else 0:.4f} "
                  f"({len(scores)} patches)")


def load_samples(root):
    """root/<patch>/ holds one image and its mask (*_mask.png or .tif)."""
    samples = []
    for folder in sorted(os.listdir(root)):
        folder_path = os.path.join(root, folder)
        if not os.path.isdir(folder_path):
            continue
        img_path, mask_path = None, None
        for name in os.listdir(folder_path):
            path = os.path.join(folder_path, name)
            if name.lower().endswith(("_mask.png", "_mask.tif")):
                mask_path = path
            elif name.lower().endswith((".png", ".tif")):
                img_path = path
        if img_path and mask_path:
            samples.append((img_path, mask_path))
    return samples


def train_unet(model, device, train_dir, save_dir, epochs=75, batch_size=4, val_fraction=0.15):
    samples = load_samples(train_dir)
    print(f"Total samples: {len(samples)}")

    random.shuffle(samples)
    split_idx = int((1 - val_fraction) * len(samples) + 1e-9)
    train_samples = samples[:split_idx]
    val_samples = samples[split_idx:]
    print(f"Training: {len(train_samples)} | Validation: {len(val_samples)}")

    train_ds = SimpleDataset(train_samples, augment=True)
    val_ds = SimpleDataset(val_samples, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, num_workers=0)

    dice_loss_fn = DiceLoss()
    bce_loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(device))

    def combined_loss(preds, masks):
        return 0.5 * dice_loss_fn(preds, masks) + 0.5 * bce_loss_fn(preds, masks)

    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    train_losses, val_losses, val_dices = [], [], []

    best_val_dice = -1.0
    best_model_path = os.path.join(save_dir, "best_model.pth")

    for epoch in range(epochs):
        # --- Train ---
        model.train()
        total_loss = 0
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            optimizer.zero_grad()
            out = model(img)
            loss = combined_loss(out, mask)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)

        # --- Validate ---
        model.eval()
        val_loss_total, total_dice = 0, 0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                out = model(img)
                val_loss_total += combined_loss(out, mask).item()
                preds = (torch.sigmoid(out) > 0.5).float()
                total_dice += dice_score(preds, mask).item()

        avg_val_loss = val_loss_total / len(val_loader)
        avg_val_dice = total_dice / len(val_loader)

        scheduler.step()

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        val_dices.append(avg_val_dice)

        print(f"Epoch {epoch+1:3d} | Train Loss: {avg_train_loss:.4f} | "
              f"Val Loss: {avg_val_loss:.4f} | Dice: {avg_val_dice:.4f} | "
              f"LR: {scheduler.get_last_lr()[0]:.2e}")

        if avg_val_dice > best_val_dice:
            best_val_dice = avg_val_dice
            torch.save(model.state_dict(), best_model_path)
            print(f"  New best model saved (Dice: {best_val_dice:.4f})")

    print(f"\nBest Val Dice: {best_val_dice:.4f}")

    # --- Plot curves ---
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curve")

    plt.subplot(1, 2, 2)
    plt.plot(val_dices, label="Val Dice", color='green')
    plt.xlabel("Epoch")
    plt.ylabel("Dice Score")
    plt.legend()
    plt.title("Validation Dice")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"))
    plt.close()

    return best_model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train_dir", help="training patches (needed unless --checkpoint is given)")
    parser.add_argument("--test_dir", help="quadrant folders of the independent test set")
    parser.add_argument("--out", required=True, help="folder for the model, curves and predictions")
    parser.add_argument("--checkpoint", help="skip training and predict with this model")
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.train_dir and not args.checkpoint:
        parser.error("give --train_dir to train, or --checkpoint to predict")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = SimpleUNet().to(device)
    checkpoint = args.checkpoint or train_unet(model, device, args.train_dir, args.out, args.epochs,
                                               args.batch_size, args.val_fraction)
    model.load_state_dict(torch.load(checkpoint, map_location=device))

    if args.test_dir:
        predict_on_test_set(model, device, args.test_dir, args.out, input_size=256)


if __name__ == "__main__":
    main()
