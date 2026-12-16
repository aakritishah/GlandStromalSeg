"""Gland-stroma segmentation: UNI2-h encoder with a convolutional decoder.

Train:
    python uni.py --train_dir data/train_20x --test_dir data/test_quadrants --out runs/uni2h
Predict with a saved checkpoint:
    python uni.py --test_dir data/test_quadrants --out runs/uni2h --checkpoint runs/uni2h/best_model.pth

Encoders (--backbone):
    uni2-h    UNI2-h, ViT-h/14 with 8 register tokens (default)
    uni       original UNI, ViT-L/16
    imagenet  timm ViT-L/16 with ImageNet weights

UNI and UNI2-h weights are gated: request access on Hugging Face, then log in
with `huggingface-cli login` or set HF_TOKEN.
"""

import argparse
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ---------------------------
# Encoder / Decoder / Modules
# ---------------------------

class UNIEncoder(nn.Module):
    def __init__(self, backbone, pretrained=True, frozen_stages=-1):
        super().__init__()

        imagenet_stats = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)     # input scaling UNI expects
        if backbone == "uni2-h":
            # architecture settings from the UNI repository
            self.backbone = timm.create_model(
                "hf-hub:MahmoodLab/UNI2-h", pretrained=pretrained,
                img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
                mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                reg_tokens=8, dynamic_img_size=True)
            mean, std = imagenet_stats
        elif backbone == "uni":
            self.backbone = timm.create_model("hf-hub:MahmoodLab/uni", pretrained=pretrained,
                                              init_values=1e-5, dynamic_img_size=True)
            mean, std = imagenet_stats
        elif backbone == "imagenet":
            self.backbone = timm.create_model("vit_large_patch16_224", pretrained=pretrained, img_size=224)
            mean, std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)               # inputs left in [0, 1]
        else:
            raise ValueError(f"unknown backbone: {backbone}")
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        self.extract_layers = [1, 2, 3, 5, 7, 9, 11]
        self.feature_dims = [self.backbone.embed_dim] * len(self.extract_layers)

        if frozen_stages >= 0:
            self._freeze_stages(frozen_stages)

    def _freeze_stages(self, frozen_stages):
        if frozen_stages >= 0:
            if hasattr(self.backbone, "patch_embed"):
                self.backbone.patch_embed.eval()
                for param in self.backbone.patch_embed.parameters():
                    param.requires_grad = False
                
            for i in range(frozen_stages):
                if i < len(self.backbone.blocks):
                    block = self.backbone.blocks[i]
                    block.eval()
                    for param in block.parameters():
                        param.requires_grad = False
    
    def _extract_features(self, x):
        x = self.backbone.patch_embed((x - self.mean) / self.std)
        x = self.backbone._pos_embed(x)          # adds class/register tokens and positions
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)

        skip = self.backbone.num_prefix_tokens   # class + register tokens
        features = []
        # Only blocks up to the last extracted layer are needed.
        for i, block in enumerate(self.backbone.blocks[:self.extract_layers[-1] + 1]):
            x = block(x)
            if i in self.extract_layers:
                feat = x[:, skip:]
                B, L, C = feat.shape
                H = W = int(L ** 0.5)
                features.append(feat.transpose(1, 2).reshape(B, C, H, W))

        return features

    def forward(self, x):
        return self._extract_features(x)


class CBAM(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(channels // reduction, 1), 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(channels // reduction, 1), channels, 1),
            nn.Sigmoid()
        )
        
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        ca = self.channel_attention(x)
        x = x * ca
        
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        sa_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(sa_input)
        x = x * sa
        
        return x


class AdvancedEdgeDetectionModule(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.edge_conv1 = nn.Sequential(
            nn.Conv2d(channels, channels // 2, 1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True)
        )
        
        self.edge_conv_3x3 = nn.Conv2d(channels // 2, channels // 4, kernel_size=3, padding=1, bias=False)
        self.edge_conv_5x5 = nn.Conv2d(channels // 2, channels // 4, kernel_size=5, padding=2, bias=False)
        self.edge_conv_7x7 = nn.Conv2d(channels // 2, channels // 4, kernel_size=7, padding=3, bias=False)
        self.laplacian_conv = nn.Conv2d(channels // 2, channels // 4, kernel_size=3, padding=1, bias=False)
        
        try:
            self._init_edge_kernels()
        except Exception:
            pass
        
        self.edge_fusion = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels)
        )
    
    def _init_edge_kernels(self):
        sobel_h = torch.tensor([[[-1, -2, -1],
                                 [0, 0, 0],
                                 [1, 2, 1]]], dtype=torch.float32)
        sobel_v = torch.tensor([[[-1, 0, 1],
                                 [-2, 0, 2],
                                 [-1, 0, 1]]], dtype=torch.float32)
        
        if self.edge_conv_3x3.weight.shape[0] > 0:
            for i in range(self.edge_conv_3x3.weight.shape[0]):
                self.edge_conv_3x3.weight.data[i] = sobel_h if i % 2 == 0 else sobel_v
        
        laplacian = torch.tensor([[[0, -1, 0],
                                   [-1, 4, -1],
                                   [0, -1, 0]]], dtype=torch.float32)
        if self.laplacian_conv.weight.shape[0] > 0:
            for i in range(self.laplacian_conv.weight.shape[0]):
                self.laplacian_conv.weight.data[i] = laplacian
    
    def forward(self, x):
        edge_feat = self.edge_conv1(x)
        
        edge_3x3 = self.edge_conv_3x3(edge_feat)
        edge_5x5 = self.edge_conv_5x5(edge_feat)
        edge_7x7 = self.edge_conv_7x7(edge_feat)
        laplacian = self.laplacian_conv(edge_feat)
        
        edge_combined = torch.cat([edge_3x3, edge_5x5, edge_7x7, laplacian], dim=1)
        edge_output = self.edge_fusion(edge_combined)
        
        return edge_output


class ASPPModule(nn.Module):
    def __init__(self, in_channels, out_channels, rates=[3, 6, 12, 18]):
        super().__init__()
        
        self.convs = nn.ModuleList()
        
        self.convs.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        
        for rate in rates:
            self.convs.append(nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=rate, dilation=rate, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True)
            ))
        
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * (len(rates) + 2), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
    
    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        
        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=x.shape[-2:], mode='bilinear', align_corners=False)
        res.append(global_feat)
        
        res = torch.cat(res, dim=1)
        return self.project(res)


class PixelShuffleUpsample(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels * (scale_factor ** 2), 3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        x = self.conv(x)
        x = self.pixel_shuffle(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class UltraSharpDecoder(nn.Module):
    def __init__(self, encoder_dims, decoder_dim=256, num_classes=1):
        super().__init__()
        
        self.encoder_dims = encoder_dims
        self.decoder_dim = decoder_dim
        
        self.lateral_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, decoder_dim, 1, bias=False),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True)
            ) for dim in encoder_dims
        ])
        
        self.cbam_modules = nn.ModuleList([
            CBAM(decoder_dim, reduction=8) for _ in encoder_dims
        ])
        
        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(decoder_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
                nn.BatchNorm2d(decoder_dim)
            ) for _ in encoder_dims
        ])
        
        self.refinement_blocks = nn.ModuleList()
        for i in range(len(encoder_dims) - 1):
            self.refinement_blocks.append(
                nn.Sequential(
                    nn.Conv2d(decoder_dim * 2, decoder_dim, 3, padding=1, bias=False),
                    nn.BatchNorm2d(decoder_dim),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
                    nn.BatchNorm2d(decoder_dim),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
                    nn.BatchNorm2d(decoder_dim),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(decoder_dim, decoder_dim, 1, bias=False),
                    nn.BatchNorm2d(decoder_dim)
                )
            )
        
        self.edge_modules = nn.ModuleList([
            AdvancedEdgeDetectionModule(decoder_dim) for _ in range(4)
        ])
        
        self.aspp = ASPPModule(decoder_dim, decoder_dim, rates=[3, 6, 12, 18])
        self.pixel_shuffle_up = PixelShuffleUpsample(decoder_dim, decoder_dim)
        
        self.deep_sup_heads = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(decoder_dim, decoder_dim // 2, 3, padding=1),
                nn.BatchNorm2d(decoder_dim // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(decoder_dim // 2, num_classes, 1)
            ) for _ in range(len(encoder_dims) - 1)
        ])
        
        self.seg_head = nn.Sequential(
            nn.Conv2d(decoder_dim, decoder_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim, decoder_dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 2, decoder_dim // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 4, decoder_dim // 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim // 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 8, decoder_dim // 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_dim // 16),
            nn.ReLU(inplace=True),
            nn.Conv2d(decoder_dim // 16, num_classes, 1)
        )
        
    def forward(self, encoder_features, return_deep_sup=False):
        lateral_features = []
        for i, feat in enumerate(encoder_features):
            lateral_feat = self.lateral_convs[i](feat)
            lateral_feat = self.cbam_modules[i](lateral_feat)
            lateral_features.append(lateral_feat)

        fpn_features = []
        for i in range(len(lateral_features) - 1, -1, -1):
            if i == len(lateral_features) - 1:
                fpn_feat = lateral_features[i]
            else:
                upsampled = F.interpolate(
                    fpn_features[-1], 
                    size=lateral_features[i].shape[-2:],
                    mode='bilinear', 
                    align_corners=False
                )
                fpn_feat = lateral_features[i] + upsampled
            
            refined = self.fpn_convs[i](fpn_feat)
            fpn_feat = F.relu(refined + fpn_feat)
            fpn_features.append(fpn_feat)
        
        fpn_features = fpn_features[::-1]

        current_feat = fpn_features[-1]
        deep_sup_outputs = []
        edge_idx = 0
        
        for i in range(len(fpn_features) - 2, -1, -1):
            upsampled = F.interpolate(
                current_feat,
                size=fpn_features[i].shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            
            fused = torch.cat([upsampled, fpn_features[i]], dim=1)
            refined = self.refinement_blocks[len(fpn_features) - 2 - i](fused)
            current_feat = F.relu(refined + upsampled)
            
            if edge_idx < len(self.edge_modules):
                edge_feat = self.edge_modules[edge_idx](current_feat)
                current_feat = current_feat + 0.5 * edge_feat
                edge_idx += 1
            
            if return_deep_sup and i < len(self.deep_sup_heads):
                deep_sup_outputs.append(self.deep_sup_heads[i](current_feat))
        
        current_feat = self.aspp(current_feat)
        
        if current_feat.shape[-1] < 56:
            current_feat = self.pixel_shuffle_up(current_feat)
        
        seg_logits = self.seg_head(current_feat)
        
        if return_deep_sup:
            return seg_logits, deep_sup_outputs
        return seg_logits


class UNISegmentationModel(nn.Module):
    def __init__(self, backbone, decoder_dim=256, num_classes=1, frozen_stages=-1, pretrained=True):
        super().__init__()
        
        self.encoder = UNIEncoder(backbone, pretrained=pretrained, frozen_stages=frozen_stages)
        
        self.decoder = UltraSharpDecoder(
            encoder_dims=self.encoder.feature_dims,
            decoder_dim=decoder_dim,
            num_classes=num_classes
        )
        
        self.input_size = 224
        
    def forward(self, x, return_deep_sup=False):
        original_size = x.shape[-2:]
        
        if x.shape[-2:] != (self.input_size, self.input_size):
            x_resized = F.interpolate(x, size=(self.input_size, self.input_size), 
                                    mode='bilinear', align_corners=False)
        else:
            x_resized = x
        
        encoder_features = self.encoder(x_resized)
        
        if return_deep_sup:
            seg_logits, deep_sup_outputs = self.decoder(encoder_features, return_deep_sup=True)
        else:
            seg_logits = self.decoder(encoder_features)
        
        if seg_logits.shape[-2:] != original_size:
            seg_logits = F.interpolate(seg_logits, size=original_size, 
                                     mode='bilinear', align_corners=False)
        
        if return_deep_sup:
            deep_sup_resized = []
            for ds_out in deep_sup_outputs:
                ds_out_resized = F.interpolate(ds_out, size=original_size, 
                                              mode='bilinear', align_corners=False)
                deep_sup_resized.append(ds_out_resized)
            return seg_logits, deep_sup_resized
        
        return seg_logits

# ---------------------------
# Losses & metrics
# ---------------------------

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


class EnhancedBoundaryLoss(nn.Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        
        kernel_x = torch.tensor([[[-1, 0, 1],
                                  [-2, 0, 2],
                                  [-1, 0, 1]]], dtype=torch.float32, device=inputs.device).unsqueeze(0)
        kernel_y = torch.tensor([[[-1, -2, -1],
                                  [0, 0, 0],
                                  [1, 2, 1]]], dtype=torch.float32, device=inputs.device).unsqueeze(0)
        
        kernel_laplacian = torch.tensor([[[0, -1, 0],
                                          [-1, 4, -1],
                                          [0, -1, 0]]], dtype=torch.float32, device=inputs.device).unsqueeze(0)
        
        total_loss = 0
        
        pred_x = F.conv2d(inputs, kernel_x, padding=1)
        pred_y = F.conv2d(inputs, kernel_y, padding=1)
        pred_boundary = torch.sqrt(pred_x ** 2 + pred_y ** 2 + 1e-6)
        
        target_x = F.conv2d(targets, kernel_x, padding=1)
        target_y = F.conv2d(targets, kernel_y, padding=1)
        target_boundary = torch.sqrt(target_x ** 2 + target_y ** 2 + 1e-6)
        
        total_loss += F.mse_loss(pred_boundary, target_boundary)
        
        pred_lap = F.conv2d(inputs, kernel_laplacian, padding=1)
        target_lap = F.conv2d(targets, kernel_laplacian, padding=1)
        total_loss += 0.5 * F.mse_loss(pred_lap, target_lap)
        
        return total_loss


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2.5, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        TP = (inputs * targets).sum()
        FP = ((1 - targets) * inputs).sum()
        FN = (targets * (1 - inputs)).sum()
        
        tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)
        return 1 - tversky


def dice_score(preds, targets, smooth=1e-6):
    preds = preds.view(-1)
    targets = targets.view(-1)
    intersection = (preds * targets).sum()
    return (2. * intersection + smooth) / (preds.sum() + targets.sum() + smooth)

# ---------------------------
# Dataset
# ---------------------------

class SimpleDataset(Dataset):
    def __init__(self, samples, augment=False, input_size=224):
        self.samples = samples
        self.augment = augment
        self.input_size = input_size
        
        self.base_transform = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor()
        ])
        
        if augment:
            self.augment_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=25),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.augment:
            seed = int(torch.randint(0, 2**31, (1,)))
            torch.manual_seed(seed)
            img = self.augment_transform(img)
            torch.manual_seed(seed)
            mask = self.augment_transform(mask)

        img = self.base_transform(img)
        mask = self.base_transform(mask)
        mask = (mask > 0.5).float()

        return img, mask

# ---------------------------
# Training
# ---------------------------

def load_samples(root):
    """root/<patch>/ holds one image (.png) and its mask (*_mask.png)."""
    samples = []
    for folder in sorted(os.listdir(root)):
        folder_path = os.path.join(root, folder)
        if not os.path.isdir(folder_path):
            continue
        img_path, mask_path = None, None
        for name in os.listdir(folder_path):
            if name.lower().endswith("_mask.png"):
                mask_path = os.path.join(folder_path, name)
            elif name.lower().endswith(".png"):
                img_path = os.path.join(folder_path, name)
        if img_path and mask_path:
            samples.append((img_path, mask_path))
    return samples


def train(model, device, train_dir, save_dir, epochs=70, batch_size=5, val_fraction=0.18, num_workers=2):
    samples = load_samples(train_dir)
    random.shuffle(samples)
    split = int((1 - val_fraction) * len(samples) + 1e-9)
    train_samples, val_samples = samples[:split], samples[split:]
    print(f"Training samples: {len(train_samples)} | Validation samples: {len(val_samples)}")

    train_loader = DataLoader(SimpleDataset(train_samples, augment=True), batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(SimpleDataset(val_samples), batch_size=batch_size, num_workers=num_workers)

    dice_loss = DiceLoss()
    focal_loss = FocalLoss(alpha=1, gamma=2.5)
    boundary_loss = EnhancedBoundaryLoss()
    tversky_loss = TverskyLoss(alpha=0.3, beta=0.7)
    
    def combined_loss(preds, masks, deep_sup_outputs=None):
        main_loss = (
            0.25 * dice_loss(preds, masks) + 
            0.35 * focal_loss(preds, masks) + 
            0.25 * boundary_loss(preds, masks) +
            0.15 * tversky_loss(preds, masks)
        )
        
        if deep_sup_outputs is not None:
            for ds_out in deep_sup_outputs:
                ds_loss = (
                    0.3 * dice_loss(ds_out, masks) + 
                    0.5 * focal_loss(ds_out, masks) +
                    0.2 * boundary_loss(ds_out, masks)
                )
                main_loss += 0.3 * ds_loss
        
        return main_loss

    encoder_params = list(model.encoder.parameters())
    decoder_params = list(model.decoder.parameters())
    
    optimizer = torch.optim.AdamW([
        {'params': encoder_params, 'lr': 3e-6},
        {'params': decoder_params, 'lr': 3e-4}
    ], weight_decay=5e-5)
    
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=25, T_mult=2, eta_min=1e-7)

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_dice": []}
    best_path = os.path.join(save_dir, "best_model.pth")
    best_dice = -1.0

    for epoch in range(epochs):
        model.train()
        total = 0.0
        for img, mask in train_loader:
            img, mask = img.to(device), mask.to(device)
            optimizer.zero_grad()
            out, deep_sup = model(img, return_deep_sup=True)
            loss = combined_loss(out, mask, deep_sup)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            total += loss.item()

        model.eval()
        val_loss, correct, pixels, dice = 0.0, 0, 0, 0.0
        with torch.no_grad():
            for img, mask in val_loader:
                img, mask = img.to(device), mask.to(device)
                out = model(img)
                val_loss += combined_loss(out, mask).item()
                preds = (torch.sigmoid(out) > 0.5).float()
                correct += (preds == mask).sum().item()
                pixels += preds.numel()
                dice += dice_score(preds, mask).item()
        scheduler.step()

        history["train_loss"].append(total / len(train_loader))
        history["val_loss"].append(val_loss / len(val_loader))
        history["val_acc"].append(correct / pixels)
        history["val_dice"].append(dice / len(val_loader))
        print(f"Epoch {epoch + 1} | train loss {history['train_loss'][-1]:.4f} | "
              f"val loss {history['val_loss'][-1]:.4f} | val acc {history['val_acc'][-1]:.4f} | "
              f"val Dice {history['val_dice'][-1]:.4f}")

        if history["val_dice"][-1] > best_dice:
            best_dice = history["val_dice"][-1]
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), **history}, best_path)

    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(history["train_loss"], label="train")
    axs[0].plot(history["val_loss"], label="validation")
    axs[0].set_title("Loss")
    axs[0].legend()
    axs[1].plot(history["val_dice"])
    axs[1].set_title("Validation Dice")
    axs[2].plot(history["val_acc"])
    axs[2].set_title("Validation pixel accuracy")
    for ax in axs:
        ax.set_xlabel("Epoch")
    fig.tight_layout()
    fig.savefig(os.path.join(save_dir, "training_curves.png"), dpi=200)
    plt.close(fig)

    print(f"Best validation Dice: {best_dice:.4f}")
    return best_path


# ---------------------------
# Inference on the test set
# ---------------------------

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


def load_checkpoint(model, path, device):
    data = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(data["model_state_dict"] if "model_state_dict" in data else data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", default="uni2-h", choices=["uni2-h", "uni", "imagenet"])
    parser.add_argument("--train_dir", help="training patches (needed unless --checkpoint is given)")
    parser.add_argument("--test_dir", help="quadrant folders of the independent test set")
    parser.add_argument("--out", required=True, help="folder for checkpoints, curves and predictions")
    parser.add_argument("--checkpoint", help="skip training and predict with this model")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--val_fraction", type=float, default=0.18)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.train_dir and not args.checkpoint:
        parser.error("give --train_dir to train, or --checkpoint to predict")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = UNISegmentationModel(args.backbone, frozen_stages=2, pretrained=not args.checkpoint).to(device)

    checkpoint = args.checkpoint or train(model, device, args.train_dir, args.out, args.epochs,
                                          args.batch_size, args.val_fraction, args.num_workers)
    load_checkpoint(model, checkpoint, device)

    if args.test_dir:
        predict_on_test_set(model, device, args.test_dir, args.out, input_size=224)


if __name__ == "__main__":
    main()
