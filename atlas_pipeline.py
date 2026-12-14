"""
ATLAS training pipeline in one file.

Steps
  1. Preprocessing (ASPN): per-slice z-score, 2nd-98th percentile clipping, rescale to [0, 1]
  2. Multiphase slice dataset and augmentation
  3. ATLAS model (three DenseNet-121 encoders, phase attention, CBAM, shared decoder)
  4. Loss: 0.4 Focal + 0.4 Dice + 0.2 BCE
  5. Training and evaluation of ATLAS             -> python atlas_pipeline.py atlas ...
  6. Fine-tuning of the liver segmentation model  -> python atlas_pipeline.py liver ...
  7. Post-processing of predicted tumor masks: postprocess_simple() (pixel, 3D-connectivity and liver-extent
     filters) and postprocess_masks() (liver/body masking, slice repair, fragment removal)
  8. Inference on a new patient: ATLAS + liver model + post-processing -> TTV, TBR, NTV
                                                  -> python atlas_pipeline.py predict ...

Expected input (all paths are given on the command line; nothing is hard-coded)
  ATLAS data folder, one per cohort or split:
      <folder>/<patient>/N/<slice>.npy      non-contrast slice
      <folder>/<patient>/A/<slice>.npy      arterial slice
      <folder>/<patient>/P/<slice>.npy      portal venous slice
      <folder>/<patient>/mask/<slice>.npy   tumor mask (0/1) on the portal venous slice
    Slices are 2D arrays. In training folders, slices without tumor are removed ("path") or kept
    ("path:keep", e.g. for a cohort in which every slice contains tumor). Validation and test folders
    always keep all slices.
  Liver data folder:
      <folder>/<patient>/image.npy          [slices, H, W] portal venous
      <folder>/<patient>/mask.npy           [slices, H, W] liver mask (0/1)

  Patient to predict (predict command): three raw CT volumes, each [slices, H, W], in the same slice order:
      N.npy, A.npy, P.npy   (non-contrast, arterial, portal venous; same size and slice positions)
    plus the in-plane pixel spacing and slice thickness in mm (from the DICOM header).

Examples
  python atlas_pipeline.py atlas --train_dir A B:keep --val_dir C --test_dir D E --output_dir out
  python atlas_pipeline.py liver --train_dir L1 L2 --val_dir L3 --pretrained liver_base.pth --output_dir out
  python atlas_pipeline.py predict --patient_dir P1 --atlas_weights atlas.pth --liver_weights liver.pth \
         --pixel_spacing 0.7 --slice_thickness 5 --output_dir out

Settings used for the reported results
  Preprocessing   per-slice z-score, 2nd-98th percentile clipping, rescale to [0, 1], resize to 256 x 256
  ATLAS training  Adam, lr 1e-4, batch 8, up to 200 epochs, early stopping (patience 20) on validation Dice,
                  ReduceLROnPlateau (factor 0.5, patience 10), loss 0.4 Focal + 0.4 Dice + 0.2 BCE
  Liver model     fine-tuned from pretrained weights, Adam lr 1e-5, Dice + cross-entropy, early stopping
                  (patience 5), batch 16, up to 30 epochs
  Post-processing simple (default): postprocess_simple(); advanced: postprocess_masks(); choose with --postprocess
"""

import argparse
import json
import os
import random
from collections import OrderedDict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import binary_closing, distance_transform_edt
from scipy.ndimage import label as nd_label
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PHASES = ("N", "A", "P")


# --------------------------------------------------------------------------- #
# 1. Preprocessing
# --------------------------------------------------------------------------- #
def aspn(image):
    """Adaptive slice-level preprocessing normalization.

    x' = (x - mean) / (std + eps); clip to the 2nd and 98th percentile; rescale to [0, 1].
    Returns [H, W, 1] float32.
    """
    if image.ndim > 2:
        image = image[..., 0]
    image = image.astype(np.float32)
    image = (image - image.mean()) / (image.std() + 1e-8)
    p2, p98 = np.percentile(image, (2, 98))
    image = (np.clip(image, p2, p98) - p2) / (p98 - p2 + 1e-8)
    return image[..., None]


def get_transforms(image_size, train):
    import albumentations as A                      # needed for training only
    from albumentations.pytorch import ToTensorV2
    if train:
        return A.Compose([
            A.Resize(image_size, image_size),
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.15, rotate_limit=15, p=0.5),
            A.ElasticTransform(sigma=10, p=0.2),
            A.GridDistortion(p=0.2),
            A.GaussianBlur(p=0.3),
            A.RandomBrightnessContrast(p=0.3),
            ToTensorV2(),
        ])
    return A.Compose([A.Resize(image_size, image_size), ToTensorV2()])


# --------------------------------------------------------------------------- #
# 2. Datasets
# --------------------------------------------------------------------------- #
def collect_samples(folder, keep_empty):
    samples = []
    for pid in sorted(os.listdir(folder)):
        dirs = [os.path.join(folder, pid, d) for d in (*PHASES, "mask")]
        if not all(os.path.isdir(d) for d in dirs):
            continue
        files = set.intersection(*[{f for f in os.listdir(d) if f.endswith(".npy")} for d in dirs])
        for fn in sorted(files):
            n_p, a_p, p_p, m_p = (os.path.join(d, fn) for d in dirs)
            if not keep_empty and not np.any(np.load(m_p) == 1):
                continue
            samples.append(dict(patient_id=pid, n_path=n_p, a_path=a_p, p_path=p_p, mask_path=m_p))
    return samples


class MultiPhaseDataset(Dataset):
    """Slice triplets (N, A, P) with the tumor mask; each phase is repeated to 3 channels (9 in total)."""

    def __init__(self, folders, image_size=256, train=False):
        self.samples = []
        for spec in folders:
            path, _, flag = spec.partition(":")
            # empty (tumor-free) slices are removed from training data only; validation and test keep all slices
            s = collect_samples(path, keep_empty=(flag == "keep") or not train)
            print(f"  {os.path.basename(os.path.normpath(path))}: {len(s)} slices")
            self.samples.extend(s)
        self.transform = get_transforms(image_size, train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        phases = [np.repeat(aspn(np.load(s[k])), 3, axis=-1) for k in ("n_path", "a_path", "p_path")]
        image = np.concatenate(phases, axis=-1)                        # [H, W, 9]
        mask = np.load(s["mask_path"])
        if mask.ndim > 2:
            mask = mask[..., 0]
        mask = (mask.astype(np.uint8) * 255) if mask.dtype == bool else mask.astype(np.uint8)
        out = self.transform(image=image, mask=mask[..., None])
        image, mask = out["image"].float(), out["mask"].float()
        if mask.max() > 1.0:
            mask = mask / 255.0
        if mask.ndim == 3 and mask.shape[-1] == 1:
            mask = mask.squeeze(-1)
        return image, mask.unsqueeze(0) if mask.ndim == 2 else mask


class LiverSliceDataset(Dataset):
    """Portal venous slices with the liver mask; each patient volume is cached once."""

    def __init__(self, folders, image_size=256, augment=False):
        self.image_size, self.augment = image_size, augment
        self.index, self._cache = [], {}
        for folder in folders:
            for pid in sorted(os.listdir(folder)):
                pdir = os.path.join(folder, pid)
                if not (os.path.exists(os.path.join(pdir, "image.npy"))
                        and os.path.exists(os.path.join(pdir, "mask.npy"))):
                    continue
                n = np.load(os.path.join(pdir, "image.npy"), mmap_mode="r").shape[0]
                self.index.extend((pdir, k) for k in range(n))
        print(f"  {len(self.index)} slices")

    def _load(self, pdir):
        if pdir not in self._cache:
            self._cache[pdir] = (np.load(os.path.join(pdir, "image.npy")),
                                 np.load(os.path.join(pdir, "mask.npy")))
        return self._cache[pdir]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        pdir, k = self.index[idx]
        images, masks = self._load(pdir)
        s = self.image_size
        img = images[k].astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)         # per-slice min-max
        img = cv2.resize(img, (s, s))
        mask = cv2.resize(masks[k].astype(np.uint8), (s, s), interpolation=cv2.INTER_NEAREST)
        if self.augment:
            if random.random() < 0.5:
                img, mask = np.fliplr(img).copy(), np.fliplr(mask).copy()
            if random.random() < 0.3:
                M = cv2.getRotationMatrix2D((s / 2, s / 2), random.uniform(-10, 10), 1.0)
                img = cv2.warpAffine(img, M, (s, s))
                mask = cv2.warpAffine(mask, M, (s, s), flags=cv2.INTER_NEAREST)
        return torch.from_numpy(img).float().unsqueeze(0), torch.from_numpy(mask).long()


# --------------------------------------------------------------------------- #
# 3. Models
# --------------------------------------------------------------------------- #
def clean_state_dict(sd):
    if sd and next(iter(sd)).startswith("module."):
        return OrderedDict((k.replace("module.", "", 1), v) for k, v in sd.items())
    return sd


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        avg_p = x.mean(dim=1, keepdim=True)
        max_p = x.max(dim=1, keepdim=True)[0]
        att = torch.sigmoid(self.conv(torch.cat([avg_p, max_p], dim=1)))
        return x * att, att


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(1, channels // reduction)
        self.avg_pool, self.max_pool = nn.AdaptiveAvgPool2d(1), nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(nn.Conv2d(channels, mid, 1), nn.ReLU(inplace=True), nn.Conv2d(mid, channels, 1))

    def forward(self, x):
        att = torch.sigmoid(self.fc(self.avg_pool(x)) + self.fc(self.max_pool(x)))
        return x * att, att


class CBAM(nn.Module):
    def __init__(self, channels, kernel_size=7, reduction=16):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        x, ca = self.channel_attention(x)
        x, sa = self.spatial_attention(x)
        return x, (ca, sa)


class PhaseAttention(nn.Module):
    """Learns one weight per phase from the concatenated N, A and P features at each scale."""

    def __init__(self, channels):
        super().__init__()
        cc = 3 * channels
        hid = max(4, cc // 4)
        self.attention = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cc, hid, 1), nn.ReLU(inplace=True),
                                       nn.Conv2d(hid, 3, 1), nn.Softmax(dim=1))

    def forward(self, feats):
        w = self.attention(torch.cat(feats, dim=1))
        return sum(f * w[:, i:i + 1] for i, f in enumerate(feats)), w.squeeze()


class MultiPhaseEncoder(nn.Module):
    def __init__(self, name="densenet121", pretrained=True):
        super().__init__()
        import segmentation_models_pytorch as smp
        kw = dict(in_channels=3, weights="imagenet" if pretrained else None)
        self.n_encoder = smp.encoders.get_encoder(name, **kw)
        self.a_encoder = smp.encoders.get_encoder(name, **kw)
        self.p_encoder = smp.encoders.get_encoder(name, **kw)
        ch = self.n_encoder.out_channels
        self.attention_modules = nn.ModuleList([PhaseAttention(c) for c in ch])
        self.cbam_modules = nn.ModuleList([CBAM(c) for c in ch])

    def forward(self, x):
        nf, af, pf = self.n_encoder(x[:, 0:3]), self.a_encoder(x[:, 3:6]), self.p_encoder(x[:, 6:9])
        out, pw, cb = [], [], []
        for i in range(len(nf)):
            f, w = self.attention_modules[i]([nf[i], af[i], pf[i]])
            f, c = self.cbam_modules[i](f)
            out.append(f), pw.append(w), cb.append(c)
        return out, pw, cb


class ATLAS(nn.Module):
    """Returns (logits, phase weights, CBAM attentions)."""

    def __init__(self, pretrained=True, name="densenet121", dec_ch=(256, 128, 64, 32, 16)):
        super().__init__()
        self.encoder = MultiPhaseEncoder(name, pretrained)
        enc_ch = self.encoder.n_encoder.out_channels[::-1]
        blocks = nn.ModuleList()
        for i, dc in enumerate(dec_ch):
            ic = enc_ch[0] if i == 0 else dec_ch[i - 1] + enc_ch[i]
            blocks.append(nn.Sequential(
                nn.Conv2d(ic, dc, 3, padding=1), nn.BatchNorm2d(dc), nn.ReLU(True),
                nn.Conv2d(dc, dc, 3, padding=1), nn.BatchNorm2d(dc), nn.ReLU(True)))
        self.decoder = blocks
        self.segmentation_head = nn.Conv2d(dec_ch[-1], 1, 1)

    def forward(self, x):
        feats, pw, cb = self.encoder(x)
        feats = feats[::-1]
        x = feats[0]
        for i, blk in enumerate(self.decoder):
            if i == 0:
                x = blk(x)
            else:
                x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
                if i < len(feats):
                    sk = feats[i]
                    if x.shape[2:] != sk.shape[2:]:
                        x = F.interpolate(x, size=sk.shape[2:], mode="bilinear", align_corners=True)
                    x = torch.cat([x, sk], dim=1)
                x = blk(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return self.segmentation_head(x), pw, cb

    def load_weights(self, path, device):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        self.load_state_dict(clean_state_dict(ckpt.get("model_state_dict", ckpt)))
        return self


class DenseBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o)
        self.conv2, self.bn2 = nn.Conv2d(o + i, o, 3, 1, 1), nn.BatchNorm2d(o)
        self.conv3, self.bn3 = nn.Conv2d(2 * o + i, o, 1, 1, 0), nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        c1 = self.relu(self.bn1(self.conv1(x)))
        c2 = self.relu(self.bn2(self.conv2(torch.cat([x, c1], dim=1))))
        return self.relu(self.bn3(self.conv3(torch.cat([x, c1, c2], dim=1))))


class UpBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.TransposeConv, self.bn1, self.relu = nn.ConvTranspose2d(i, o, 2, 2), nn.BatchNorm2d(o), nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn1(self.TransposeConv(x)))


class UpDenseBlock(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.conv0, self.bn0 = nn.Conv2d(i, o, 1, 1, 0), nn.BatchNorm2d(o)
        self.conv1, self.bn1 = nn.Conv2d(o, o, 3, 1, 1), nn.BatchNorm2d(o)
        self.conv2, self.bn2 = nn.Conv2d(o * 2, o, 3, 1, 1), nn.BatchNorm2d(o)
        self.conv3, self.bn3 = nn.Conv2d(o * 3, o, 1, 1, 0), nn.BatchNorm2d(o)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn0(self.conv0(x)))
        c1 = self.relu(self.bn1(self.conv1(x)))
        c2 = self.relu(self.bn2(self.conv2(torch.cat([x, c1], dim=1))))
        return self.relu(self.bn3(self.conv3(torch.cat([x, c1, c2], dim=1))))


class LiverNet(nn.Module):
    """Dense U-Net for the liver (1 input channel, 2 output classes). Returns logits."""

    def __init__(self, img_ch=1, out_ch=2):
        super().__init__()
        self.Maxpool = nn.MaxPool2d(2, 2)
        self.Conv1, self.Conv2 = DenseBlock(img_ch, 64), DenseBlock(64, 128)
        self.Conv3, self.Conv4, self.Conv5 = DenseBlock(128, 256), DenseBlock(256, 512), DenseBlock(512, 512)
        self.Up5, self.Up_conv5 = UpBlock(512, 512), UpDenseBlock(1024, 512)
        self.Up4, self.Up_conv4 = UpBlock(512, 512), UpDenseBlock(1024, 256)
        self.Up3, self.Up_conv3 = UpBlock(256, 256), UpDenseBlock(512, 128)
        self.Up2, self.Up_conv2 = UpBlock(128, 128), UpDenseBlock(256, 64)
        self.Up1, self.Up_conv1 = UpBlock(64, 64), UpDenseBlock(128, 64)
        self.Outconv = nn.Conv2d(64, out_ch, 3, 1, 1)

    def forward(self, x):
        x1 = self.Conv1(x)
        x2 = self.Conv2(self.Maxpool(x1))
        x3 = self.Conv3(self.Maxpool(x2))
        x4 = self.Conv4(self.Maxpool(x3))
        x5 = self.Conv5(self.Maxpool(x4))
        x6 = self.Maxpool(x5)
        d5 = self.Up_conv5(torch.cat([x5, self.Up5(x6)], dim=1))
        d4 = self.Up_conv4(torch.cat([x4, self.Up4(d5)], dim=1))
        d3 = self.Up_conv3(torch.cat([x3, self.Up3(d4)], dim=1))
        d2 = self.Up_conv2(torch.cat([x2, self.Up2(d3)], dim=1))
        d1 = self.Up_conv1(torch.cat([x1, self.Up1(d2)], dim=1))
        return self.Outconv(d1)

    def load_weights(self, path, device):
        sd = torch.load(path, map_location=device, weights_only=False)
        if isinstance(sd, dict) and "model_state_dict" in sd:
            sd = sd["model_state_dict"]
        self.load_state_dict(clean_state_dict(sd))
        return self


# --------------------------------------------------------------------------- #
# 4. Loss
# --------------------------------------------------------------------------- #
class FocalLoss(nn.Module):
    """Binary focal loss; down-weights easy pixels to focus on small or hard tumors."""

    def __init__(self, alpha=0.5, gamma=2.0, eps=1e-5):
        super().__init__()
        self.alpha, self.gamma, self.eps = alpha, gamma, eps

    def forward(self, logits, target):
        p = torch.clamp(torch.sigmoid(logits), self.eps, 1 - self.eps)
        pt = target * p + (1 - target) * (1 - p)
        bce = -target * torch.log(p) - (1 - target) * torch.log(1 - p)
        focal = (1 - pt) ** self.gamma * bce
        return (self.alpha * target * focal + (1 - self.alpha) * (1 - target) * focal).mean()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(2, 3))
        union = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
        return 1 - ((2.0 * inter + self.smooth) / (union + self.smooth)).mean()


class ATLASLoss(nn.Module):
    """0.4 Focal + 0.4 Dice + 0.2 BCE."""

    def __init__(self, w_focal=0.4, w_dice=0.4, w_bce=0.2):
        super().__init__()
        self.focal, self.dice, self.bce = FocalLoss(), DiceLoss(), nn.BCEWithLogitsLoss()
        self.w = (w_focal, w_dice, w_bce)

    def forward(self, logits, target):
        return (self.w[0] * self.focal(logits, target) + self.w[1] * self.dice(logits, target)
                + self.w[2] * self.bce(logits, target))


def dice_score(pred, target, eps=1e-5):
    return (2.0 * (pred * target).sum() + eps) / (pred.sum() + target.sum() + eps)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# 5. Train and evaluate ATLAS
# --------------------------------------------------------------------------- #
def make_loader(folders, args, train):
    ds = MultiPhaseDataset(folders, image_size=args.image_size, train=train)
    return DataLoader(ds, batch_size=args.batch_size, shuffle=train,
                      num_workers=args.num_workers, pin_memory=True)


def train_atlas(args, device):
    from tqdm import tqdm
    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, args.model_name)

    model = ATLAS(pretrained=not args.no_pretrained).to(device)
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    print("Training data:")
    train_loader = make_loader(args.train_dir, args, True)
    print("Validation data:")
    val_loader = make_loader(args.val_dir, args, False)

    criterion = ATLASLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=10)

    start_epoch, best_dice, patience = 0, -1.0, 0
    if args.resume and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch, best_dice = ckpt["epoch"] + 1, ckpt["best_dice"]

    for epoch in range(start_epoch, args.epochs):
        model.train()
        tr_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            images, masks = images.to(device), masks.to(device)
            logits, _, _ = model(images)
            loss = criterion(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        model.eval()
        val_dice = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits, _, _ = model(images)
                val_dice += dice_score((torch.sigmoid(logits) > args.threshold).float(), masks).item()
        val_dice /= len(val_loader)
        print(f"Epoch {epoch + 1}: loss={tr_loss / len(train_loader):.4f} val_dice={val_dice:.4f}")
        scheduler.step(val_dice)

        if val_dice > best_dice:
            best_dice, patience = val_dice, 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "best_dice": best_dice,
                        "config": {"image_size": args.image_size}}, ckpt_path)
        else:
            patience += 1
            if patience >= args.early_stop:
                print(f"Early stopping at epoch {epoch + 1}")
                break
    return best_dice


@torch.no_grad()
def evaluate_atlas(args, device):
    model = ATLAS(pretrained=False).to(device).load_weights(os.path.join(args.output_dir, args.model_name), device)
    model.eval()
    results, all_scores = {}, []
    for folder in args.test_dir:
        name = os.path.basename(os.path.normpath(folder.partition(":")[0]))
        print(f"Test data ({name}):")
        loader = make_loader([folder], args, False)
        scores = []
        for images, masks in loader:
            logits, _, _ = model(images.to(device))
            scores.append(dice_score((torch.sigmoid(logits) > args.threshold).float(), masks.to(device)).item())
        all_scores.extend(scores)
        results[name] = {"mean_dice": float(np.mean(scores)), "median_dice": float(np.median(scores)),
                         "std_dice": float(np.std(scores))}
    if all_scores:
        results["Overall"] = {"mean_dice": float(np.mean(all_scores)), "median_dice": float(np.median(all_scores)),
                              "std_dice": float(np.std(all_scores))}
    with open(os.path.join(args.output_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=4)
    print(json.dumps(results, indent=2))


# --------------------------------------------------------------------------- #
# 6. Fine-tune the liver model
# --------------------------------------------------------------------------- #
def liver_dice_loss(probs, target, smooth=1.0):
    fg, t = probs[:, 1], target.float()
    inter = (fg * t).sum(dim=(1, 2))
    union = fg.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
    return 1 - ((2 * inter + smooth) / (union + smooth)).mean()


def liver_dice_score(probs, target, smooth=1.0):
    fg, t = (probs[:, 1] > 0.5).float(), target.float()
    inter = (fg * t).sum(dim=(1, 2))
    union = fg.sum(dim=(1, 2)) + t.sum(dim=(1, 2))
    return ((2 * inter + smooth) / (union + smooth)).mean().item()


def finetune_liver(args, device):
    os.makedirs(args.output_dir, exist_ok=True)
    print("Training data:")
    train_ds = LiverSliceDataset(args.train_dir, args.image_size, augment=True)
    print("Validation data:")
    val_ds = LiverSliceDataset(args.val_dir, args.image_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    model = LiverNet().to(device).load_weights(args.pretrained, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best, no_improve, history = -1.0, 0, []
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for imgs, masks in train_loader:
            imgs, masks = imgs.to(device), masks.to(device)
            logits = model(imgs)
            loss = liver_dice_loss(torch.softmax(logits, dim=1), masks) + F.cross_entropy(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val = [liver_dice_score(torch.softmax(model(i.to(device)), dim=1), m.to(device)) for i, m in val_loader]
        tr_loss, val_dice = float(np.mean(losses)), float(np.mean(val))
        history.append({"epoch": epoch + 1, "train_loss": tr_loss, "val_dice": val_dice})
        print(f"Epoch {epoch + 1}/{args.epochs}: loss={tr_loss:.4f} val_dice={val_dice:.4f}")
        if val_dice > best:
            best, no_improve = val_dice, 0
            torch.save(model.state_dict(), os.path.join(args.output_dir, "liver_best.pth"))
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break
    with open(os.path.join(args.output_dir, "liver_training_log.json"), "w") as f:
        json.dump({"history": history, "best_val_dice": best}, f, indent=2)


# --------------------------------------------------------------------------- #
# 7. Post-processing of predicted tumor masks (inference)
# --------------------------------------------------------------------------- #
def _interp_slice(s1, s2):
    def signed_dt(s):
        s = s.astype(bool)
        return distance_transform_edt(s) - distance_transform_edt(~s)
    return ((signed_dt(s1) + signed_dt(s2)) / 2.0) > 0


def repair_broken_slices(mask_3d, area_ratio_thr=0.7, iou_thr=0.4, closing_radius=3, min_fragment_ratio=0.01):
    """Re-interpolate slices whose area collapses between two overlapping neighbours, apply a 3D closing,
    and remove 3D connected components smaller than min_fragment_ratio of the largest one."""
    vol = mask_3d.astype(bool).copy()
    areas = np.array([s.sum() for s in vol], dtype=float)
    for k in range(1, vol.shape[0] - 1):
        if not (vol[k] & vol[k - 1]).any() or not (vol[k] & vol[k + 1]).any():
            continue
        mean_area = (areas[k - 1] + areas[k + 1]) / 2.0
        if mean_area == 0 or areas[k] >= area_ratio_thr * mean_area:
            continue
        inter = (vol[k] & (vol[k - 1] | vol[k + 1])).sum()
        union = (vol[k] | vol[k - 1] | vol[k + 1]).sum()
        if (float(inter) / float(union) if union > 0 else 1.0) >= iou_thr:
            continue
        new_mask = _interp_slice(vol[k - 1], vol[k + 1])
        vol[k] = new_mask if new_mask.sum() > 0 else (vol[k - 1] | vol[k + 1])

    r = closing_radius
    zz, yy, xx = np.ogrid[-r:r + 1, -r:r + 1, -r:r + 1]
    vol = binary_closing(vol, structure=(zz ** 2 + yy ** 2 + xx ** 2) <= r ** 2)

    labeled, n_cc = nd_label(vol)
    if n_cc == 0:
        return vol.astype(np.uint8)
    sizes = np.array([(labeled == i).sum() for i in range(1, n_cc + 1)])
    keep = np.zeros_like(vol, dtype=bool)
    for i, sz in enumerate(sizes, start=1):
        if sz >= min_fragment_ratio * sizes.max():
            keep |= labeled == i
    return keep.astype(np.uint8)


def simple_fragment_cleanup(mask_volume, min_pixels=30):
    """Slice-wise removal of connected components smaller than min_pixels."""
    cleaned = np.zeros_like(mask_volume)
    for i in range(mask_volume.shape[0]):
        sl = mask_volume[i].astype(np.uint8)
        if sl.sum() == 0:
            continue
        labeled, n_cc = nd_label(sl)
        for cid in range(1, n_cc + 1):
            comp = labeled == cid
            if comp.sum() >= min_pixels:
                cleaned[i][comp] = 1
    return cleaned


def get_body_mask(portal_slice):
    """Largest connected body region of a portal venous slice (removes predictions outside the body)."""
    arr = portal_slice.astype(np.float32)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    norm = ((arr - mn) / (mx - mn) * 255).astype(np.uint8)
    _, binary = cv2.threshold(norm, 10, 255, cv2.THRESH_BINARY)
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if n_labels <= 1:
        return np.zeros(arr.shape, dtype=np.uint8)
    body = (labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    return cv2.erode(body, np.ones((5, 5), np.uint8))


def postprocess_masks(pred_masks, liver_masks, pixel_spacing_mm, slice_thickness_mm,
                      portal_imgs=None, buffer=2, min_px=10, small_tumor_cc_threshold=100.0):
    """pred_masks, liver_masks, portal_imgs: lists of 2D arrays (one per slice).

    1. Remove tumor voxels outside the predicted liver mask.
    2. Remove tumor voxels outside the body (if portal_imgs is given).
    3. Remove slices more than `buffer` slices beyond the liver's craniocaudal extent.
    4. Tumors >= small_tumor_cc_threshold (cc): repair broken slices, 3D closing, drop small components.
       Smaller tumors: remove slice-wise fragments below 30 pixels.
    5. Remove contours smaller than min_px pixels.
    """
    n = len(pred_masks)
    masks = [m.copy().astype(np.uint8) for m in pred_masks]
    raw_volume_cc = sum(int(m.sum()) for m in masks) * (pixel_spacing_mm ** 2) * slice_thickness_mm / 1000.0

    liver_slices = []
    if liver_masks and len(liver_masks) == n:
        for i in range(n):
            lm = liver_masks[i]
            if lm is not None and lm.sum() > 0:
                liver_slices.append(i)
                if lm.shape != masks[i].shape:
                    lm = cv2.resize(lm.astype(np.uint8), (masks[i].shape[1], masks[i].shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
                masks[i] = masks[i] * lm

    if portal_imgs is not None and len(portal_imgs) == n:
        for i in range(n):
            body = get_body_mask(portal_imgs[i])
            if body.shape != masks[i].shape:
                body = cv2.resize(body, (masks[i].shape[1], masks[i].shape[0]), interpolation=cv2.INTER_NEAREST)
            masks[i] = masks[i] * body

    if liver_slices:
        zmin, zmax = max(0, min(liver_slices) - buffer), min(n - 1, max(liver_slices) + buffer)
        for i in range(n):
            if i < zmin or i > zmax:
                masks[i] = np.zeros_like(masks[i])

    volume = np.stack(masks, axis=0)
    if volume.sum() > 0:
        volume = (repair_broken_slices(volume) if raw_volume_cc >= small_tumor_cc_threshold
                  else simple_fragment_cleanup(volume, min_pixels=30))
    masks = [volume[i] for i in range(n)]

    for i in range(n):
        if masks[i].sum() > 0:
            contours, _ = cv2.findContours(masks[i], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            clean = np.zeros_like(masks[i])
            for c in contours:
                if cv2.contourArea(c) >= min_px:
                    cv2.drawContours(clean, [c], -1, 1, cv2.FILLED)
            masks[i] = clean
    return masks


def postprocess_simple(pred_masks, liver_masks, min_pixels=30, min_slices=2, margin=3):
    """Simple post-processing used for the survival biomarkers (TTV, TBR, NTV).

    1. Remove slices with fewer than `min_pixels` tumor pixels.
    2. Remove 3D connected components that span fewer than `min_slices` slices.
    3. Clear slices more than `margin` slices outside the craniocaudal extent of the liver mask.
    """
    n = len(pred_masks)
    out = [m if int(m.sum()) >= min_pixels else np.zeros_like(m) for m in pred_masks]
    if out and any(m.any() for m in out):
        volume = np.stack(out, axis=0)
        labeled, n_cc = nd_label(volume)
        keep = np.zeros_like(volume)
        for cid in range(1, n_cc + 1):
            comp = labeled == cid
            if np.any(comp, axis=(1, 2)).sum() >= min_slices:
                keep[comp] = 1
        out = [keep[k] for k in range(n)]
    liver_slices = [i for i, lm in enumerate(liver_masks) if lm is not None and lm.sum() > 0]
    z_min, z_max = (min(liver_slices), max(liver_slices)) if liver_slices else (0, n)
    z1, z2 = max(0, z_min - margin), min(n, z_max + margin)
    for k in range(0, z1):
        out[k] = np.zeros_like(out[k])
    for k in range(z2, n):
        out[k] = np.zeros_like(out[k])
    return out


# --------------------------------------------------------------------------- #
# 8. Inference on a new patient
# --------------------------------------------------------------------------- #
def _resize_unit(arr, size):
    """Min-max scale to [0, 1], resize bilinearly (8-bit), return float32 in [0, 1]."""
    mn, mx = arr.min(), arr.max()
    u8 = ((arr - mn) / (mx - mn + 1e-8) * 255).astype(np.uint8)
    return np.array(Image.fromarray(u8).resize((size, size), Image.BILINEAR)).astype(np.float32) / 255.0


def atlas_input(n_slice, a_slice, p_slice, size=256):
    """[9, size, size]: ASPN-normalised N, A, P slices, each replicated to 3 channels."""
    chans = [np.repeat(_resize_unit(aspn(s)[..., 0], size)[None], 3, axis=0) for s in (n_slice, a_slice, p_slice)]
    return np.concatenate(chans, axis=0).astype(np.float32)


def liver_input(p_slice, size=256):
    """[1, size, size]: portal venous slice, min-max scaled per slice."""
    return _resize_unit(p_slice.astype(np.float32), size)[None]


@torch.no_grad()
def predict_patient(n_vol, a_vol, p_vol, atlas, liver, device, pixel_spacing_mm, slice_thickness_mm,
                    image_size=256, threshold=0.5, batch_size=8, postprocess="simple"):
    """Segment the tumor and liver of one patient and return the volumetric biomarkers.

    n_vol, a_vol, p_vol: raw CT volumes [slices, H, W]. Returns a dict with the masks and
    TTV (cc), liver volume (cc), TBR (%) and NTV (cc).
    """
    n, H, W = p_vol.shape
    atlas_x = torch.from_numpy(np.stack([atlas_input(n_vol[i], a_vol[i], p_vol[i], image_size) for i in range(n)]))
    liver_x = torch.from_numpy(np.stack([liver_input(p_vol[i], image_size) for i in range(n)]))
    atlas.eval(), liver.eval()

    liver_masks, raw_masks = [], []
    for start in range(0, n, batch_size):
        prob = torch.softmax(liver(liver_x[start:start + batch_size].to(device)), dim=1)[:, 1].cpu().numpy()
        liver_masks += [(cv2.resize(pr, (W, H)) > 0.5).astype(np.uint8) for pr in prob]
        out, _, _ = atlas(atlas_x[start:start + batch_size].to(device))
        pred = (torch.sigmoid(out) > threshold).float().squeeze(1).cpu().numpy()
        raw_masks += [cv2.resize(pr.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.uint8)
                      for pr in pred]

    if postprocess == "simple":
        tumor_masks = postprocess_simple(raw_masks, liver_masks)
    elif postprocess == "advanced":
        tumor_masks = postprocess_masks(raw_masks, liver_masks, pixel_spacing_mm, slice_thickness_mm,
                                        portal_imgs=[p_vol[i] for i in range(n)])
    else:
        tumor_masks = raw_masks

    voxel_cc = pixel_spacing_mm ** 2 * slice_thickness_mm / 1000.0
    ttv = float(sum(int(m.sum()) for m in tumor_masks)) * voxel_cc
    liver_cc = float(sum(int(m.sum()) for m in liver_masks)) * voxel_cc
    return {"tumor_masks": np.stack(tumor_masks), "liver_masks": np.stack(liver_masks),
            "TTV_cc": ttv, "total_liver_volume_cc": liver_cc,
            "TBR_percent": 100.0 * ttv / liver_cc if liver_cc > 0 else float("nan"),
            "NTV_cc": liver_cc - ttv}


def predict_command(args, device):
    os.makedirs(args.output_dir, exist_ok=True)
    atlas = ATLAS(pretrained=False).to(device).load_weights(args.atlas_weights, device)
    liver = LiverNet().to(device).load_weights(args.liver_weights, device)
    vols = [np.load(os.path.join(args.patient_dir, f"{ph}.npy")) for ph in PHASES]
    res = predict_patient(*vols, atlas, liver, device, args.pixel_spacing, args.slice_thickness,
                          image_size=args.image_size, threshold=args.threshold, postprocess=args.postprocess)
    np.save(os.path.join(args.output_dir, "tumor_mask.npy"), res.pop("tumor_masks"))
    np.save(os.path.join(args.output_dir, "liver_mask.npy"), res.pop("liver_masks"))
    with open(os.path.join(args.output_dir, "biomarkers.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="ATLAS training pipeline")
    sub = p.add_subparsers(dest="command", required=True)

    a = sub.add_parser("atlas", help="train and evaluate the ATLAS tumor segmentation model")
    a.add_argument("--train_dir", nargs="+", required=True, help="folders; append :keep to keep empty slices")
    a.add_argument("--val_dir", nargs="+", required=True)
    a.add_argument("--test_dir", nargs="*", default=[])
    a.add_argument("--output_dir", default="checkpoints")
    a.add_argument("--model_name", default="atlas.pth")
    a.add_argument("--mode", choices=["train", "test", "both"], default="both")
    a.add_argument("--image_size", type=int, default=256)
    a.add_argument("--epochs", type=int, default=200)
    a.add_argument("--batch_size", type=int, default=8)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--threshold", type=float, default=0.5)
    a.add_argument("--early_stop", type=int, default=20)
    a.add_argument("--num_workers", type=int, default=4)
    a.add_argument("--no_pretrained", action="store_true", help="do not load ImageNet encoder weights")
    a.add_argument("--resume", action="store_true")
    a.add_argument("--seed", type=int, default=42)

    l = sub.add_parser("liver", help="fine-tune the liver segmentation model")
    l.add_argument("--train_dir", nargs="+", required=True)
    l.add_argument("--val_dir", nargs="+", required=True)
    l.add_argument("--pretrained", required=True, help="liver weights to start from")
    l.add_argument("--output_dir", default="checkpoints")
    l.add_argument("--image_size", type=int, default=256)
    l.add_argument("--epochs", type=int, default=30)
    l.add_argument("--lr", type=float, default=1e-5)
    l.add_argument("--batch_size", type=int, default=16)
    l.add_argument("--patience", type=int, default=5)
    l.add_argument("--seed", type=int, default=42)

    q = sub.add_parser("predict", help="segment one patient and compute TTV, TBR and NTV")
    q.add_argument("--patient_dir", required=True, help="folder with N.npy, A.npy and P.npy")
    q.add_argument("--atlas_weights", required=True)
    q.add_argument("--liver_weights", required=True)
    q.add_argument("--pixel_spacing", type=float, required=True, help="in-plane pixel spacing of the original CT (mm)")
    q.add_argument("--slice_thickness", type=float, required=True, help="slice thickness (mm)")
    q.add_argument("--output_dir", default="prediction")
    q.add_argument("--image_size", type=int, default=256)
    q.add_argument("--threshold", type=float, default=0.5)
    q.add_argument("--postprocess", choices=["simple", "advanced", "none"], default="simple",
                   help="simple = pixel, 3D-connectivity and liver-extent filters; advanced = liver/body masking and slice repair")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.command == "atlas":
        if args.mode in ("train", "both"):
            print(f"Best validation Dice: {train_atlas(args, device):.4f}")
        if args.mode in ("test", "both") and args.test_dir:
            evaluate_atlas(args, device)
    elif args.command == "liver":
        finetune_liver(args, device)
    else:
        predict_command(args, device)


if __name__ == "__main__":
    main()