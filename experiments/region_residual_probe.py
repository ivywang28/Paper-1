from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import struct
import warnings
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores.*")

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors


FEATURE_CACHE_VERSION = "v2_dinov2_batchfix"


@dataclass(frozen=True)
class Sample:
    category: str
    split: str
    defect_type: str
    sample_id: str
    rgb_path: Path
    xyz_path: Path
    gt_path: Path

    @property
    def key(self) -> str:
        return f"{self.category}_{self.split}_{self.defect_type}_{self.sample_id}"

    @property
    def image_label(self) -> int:
        return 0 if self.defect_type == "good" else 1


def read_xyz_tiff(path: Path) -> np.ndarray:
    data = path.read_bytes()
    if data[:2] != b"II":
        raise ValueError(f"Only little-endian MVTec XYZ TIFF files are supported: {path}")
    magic, ifd_offset = struct.unpack_from("<HI", data, 2)
    if magic != 42:
        raise ValueError(f"Invalid TIFF magic in {path}")

    n_tags = struct.unpack_from("<H", data, ifd_offset)[0]
    tags = {}
    type_sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 6: 1, 7: 1, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8}
    for i in range(n_tags):
        off = ifd_offset + 2 + i * 12
        tag, typ, count, value = struct.unpack_from("<HHII", data, off)
        size = type_sizes.get(typ, 0) * count
        raw = data[off + 8 : off + 12] if size <= 4 else data[value : value + size]
        tags[tag] = (typ, count, value, raw)

    def values(tag: int) -> tuple[int | float, ...]:
        typ, count, _, raw = tags[tag]
        if typ == 3:
            fmt = "H"
        elif typ == 4:
            fmt = "I"
        elif typ == 11:
            fmt = "f"
        else:
            raise ValueError(f"Unsupported TIFF tag type {typ} for tag {tag} in {path}")
        return struct.unpack("<" + fmt * count, raw[: struct.calcsize("<" + fmt * count)])

    width = int(values(256)[0])
    height = int(values(257)[0])
    samples_per_pixel = int(values(277)[0])
    sample_format = tuple(int(v) for v in values(339))
    bits_per_sample = tuple(int(v) for v in values(258))
    if samples_per_pixel != 3 or sample_format != (3, 3, 3) or bits_per_sample != (32, 32, 32):
        raise ValueError(f"Unexpected XYZ TIFF layout in {path}")

    offsets = tuple(int(v) for v in values(273))
    byte_counts = tuple(int(v) for v in values(279))
    rows = []
    for offset, byte_count in zip(offsets, byte_counts):
        row = np.frombuffer(data, dtype="<f4", count=byte_count // 4, offset=offset)
        rows.append(row.reshape(1, width, samples_per_pixel))
    xyz = np.concatenate(rows, axis=0)
    if xyz.shape != (height, width, samples_per_pixel):
        raise ValueError(f"Unexpected XYZ shape {xyz.shape} in {path}")
    return xyz.astype(np.float32, copy=False)


def list_samples(root: Path, category: str, split: str) -> list[Sample]:
    split_dir = root / category / split
    samples = []
    for defect_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        rgb_dir = defect_dir / "rgb"
        xyz_dir = defect_dir / "xyz"
        gt_dir = defect_dir / "gt"
        if not rgb_dir.exists() or not xyz_dir.exists():
            continue
        for rgb_path in sorted(rgb_dir.glob("*.png")):
            sid = rgb_path.stem
            samples.append(
                Sample(
                    category=category,
                    split=split,
                    defect_type=defect_dir.name,
                    sample_id=sid,
                    rgb_path=rgb_path,
                    xyz_path=xyz_dir / f"{sid}.tiff",
                    gt_path=gt_dir / f"{sid}.png",
                )
            )
    return samples


def block_view(arr: np.ndarray, grid: int) -> np.ndarray:
    h, w = arr.shape[:2]
    h2 = (h // grid) * grid
    w2 = (w // grid) * grid
    if h2 <= 0 or w2 <= 0:
        raise ValueError(f"Image shape {(h, w)} is too small for grid={grid}")
    if h2 != h or w2 != w:
        y0 = (h - h2) // 2
        x0 = (w - w2) // 2
        arr = arr[y0 : y0 + h2, x0 : x0 + w2, ...]
        h, w = arr.shape[:2]
    ph, pw = h // grid, w // grid
    tail = arr.shape[2:]
    return arr.reshape(grid, ph, grid, pw, *tail).swapaxes(1, 2)


def patch_max(mask: np.ndarray, grid: int) -> np.ndarray:
    blocks = block_view(mask[..., None], grid)[..., 0]
    return (blocks.max(axis=(2, 3)) > 0).astype(np.uint8).reshape(-1)


def extract_rgb_features(rgb: np.ndarray, grid: int) -> np.ndarray:
    rgb = rgb.astype(np.float32) / 255.0
    blocks = block_view(rgb, grid)
    mean = blocks.mean(axis=(2, 3))
    std = blocks.std(axis=(2, 3))
    mn = blocks.min(axis=(2, 3))
    mx = blocks.max(axis=(2, 3))

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gy, gx = np.gradient(gray)
    grad = np.sqrt(gx * gx + gy * gy)
    gblocks = block_view(grad[..., None], grid)[..., 0]
    gmean = gblocks.mean(axis=(2, 3))[..., None]
    gstd = gblocks.std(axis=(2, 3))[..., None]

    feat = np.concatenate([mean, std, mn, mx, gmean, gstd], axis=-1)
    return feat.reshape(grid * grid, -1).astype(np.float32)


class DINOv2RGBExtractor:
    def __init__(self, model_name: str, image_size: int, device: str):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.model_name = model_name
        self.image_size = image_size
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = AutoModel.from_pretrained(model_name, local_files_only=True).to(self.device)
        self.model.eval()
        patch_size = int(getattr(self.model.config, "patch_size", 14))
        if image_size % patch_size != 0:
            raise ValueError(f"dinov2 image_size={image_size} must be divisible by patch_size={patch_size}")
        self.token_side = image_size // patch_size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __call__(self, rgb: np.ndarray, grid: int) -> np.ndarray:
        return self.extract_batch([rgb], grid)[0]

    def extract_batch(self, rgbs: list[np.ndarray], grid: int) -> list[np.ndarray]:
        import torch.nn.functional as F

        batch = []
        for rgb in rgbs:
            image = Image.fromarray(rgb.astype(np.uint8), mode="RGB").resize(
                (self.image_size, self.image_size), Image.Resampling.BICUBIC
            )
            arr = np.asarray(image).astype(np.float32) / 255.0
            arr = (arr - self.mean) / self.std
            batch.append(np.transpose(arr, (2, 0, 1)))
        pixel_values = self.torch.from_numpy(np.stack(batch, axis=0)).to(self.device)
        with self.torch.inference_mode():
            out = self.model(pixel_values=pixel_values)
            tokens = out.last_hidden_state[:, 1:, :]
        side = int(round(math.sqrt(tokens.shape[1])))
        if side * side != tokens.shape[1]:
            raise ValueError(f"Unexpected DINO token count {tokens.shape[1]}")
        tokens = tokens.reshape(len(rgbs), side, side, -1).permute(0, 3, 1, 2)
        if side != grid:
            if side % grid == 0:
                factor = side // grid
                tokens = F.avg_pool2d(tokens, kernel_size=factor, stride=factor)
            else:
                tokens = F.interpolate(tokens, size=(grid, grid), mode="bilinear", align_corners=False)
        tokens = tokens.permute(0, 2, 3, 1).reshape(len(rgbs), grid * grid, -1)
        arr = tokens.detach().cpu().numpy().astype(np.float32)
        return [arr[i] for i in range(arr.shape[0])]


def extract_xyz_features(xyz: np.ndarray, grid: int) -> np.ndarray:
    xyz = xyz.astype(np.float32, copy=False)
    finite = np.isfinite(xyz).all(axis=-1)
    nonzero = np.abs(xyz).sum(axis=-1) > 1e-12
    valid = finite & nonzero
    safe = np.where(valid[..., None], xyz, np.nan)
    blocks = block_view(safe, grid)
    valid_blocks = block_view(valid[..., None].astype(np.float32), grid)[..., 0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(blocks, axis=(2, 3))
        std = np.nanstd(blocks, axis=(2, 3))
        mn = np.nanmin(blocks, axis=(2, 3))
        mx = np.nanmax(blocks, axis=(2, 3))

    valid_ratio = valid_blocks.mean(axis=(2, 3))[..., None]
    coord_range = mx - mn

    z = np.where(valid, xyz[..., 2], np.nan)
    gy, gx = np.gradient(np.nan_to_num(z, nan=np.nanmedian(z)))
    grad = np.sqrt(gx * gx + gy * gy)
    grad = np.where(valid, grad, np.nan)
    gblocks = block_view(grad[..., None], grid)[..., 0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        gmean = np.nanmean(gblocks, axis=(2, 3))[..., None]
        gstd = np.nanstd(gblocks, axis=(2, 3))[..., None]

    feat = np.concatenate([mean, std, coord_range, valid_ratio, gmean, gstd], axis=-1)
    feat = np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)
    return feat.reshape(grid * grid, -1).astype(np.float32)


def patch_positions(grid: int) -> np.ndarray:
    yy, xx = np.meshgrid(np.arange(grid), np.arange(grid), indexing="ij")
    pos = np.stack([yy, xx], axis=-1).reshape(-1, 2).astype(np.float32)
    return pos / max(grid - 1, 1)


def cache_path(
    cache_dir: Path,
    sample: Sample,
    grid: int,
    rgb_feature: str,
    dinov2_model: str,
    dinov2_image_size: int,
) -> Path:
    cache_version = FEATURE_CACHE_VERSION if rgb_feature == "dinov2" else "v1"
    raw = (
        f"{cache_version}|{sample.rgb_path}|{sample.xyz_path}|{sample.gt_path}|"
        f"{grid}|{rgb_feature}|{dinov2_model}|{dinov2_image_size}"
    )
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return cache_dir / f"{sample.key}_{digest}.npz"


def load_or_extract(
    sample: Sample,
    grid: int,
    cache_dir: Path,
    rgb_feature: str,
    dinov2_extractor: DINOv2RGBExtractor | None,
    dinov2_model: str,
    dinov2_image_size: int,
    payload_cache: dict[str, dict[str, np.ndarray]] | None = None,
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_path(cache_dir, sample, grid, rgb_feature, dinov2_model, dinov2_image_size)
    cache_key = str(out)
    if payload_cache is not None and cache_key in payload_cache:
        return payload_cache[cache_key]
    if out.exists():
        with np.load(out) as data:
            payload = {k: data[k] for k in data.files}
        if payload_cache is not None:
            payload_cache[cache_key] = payload
        return payload

    rgb = np.array(Image.open(sample.rgb_path).convert("RGB"))
    xyz = read_xyz_tiff(sample.xyz_path)
    if sample.gt_path.exists():
        gt = np.array(Image.open(sample.gt_path).convert("L"))
    else:
        gt = np.zeros(rgb.shape[:2], dtype=np.uint8)

    if rgb_feature == "handcrafted":
        rgb_feat = extract_rgb_features(rgb, grid)
    elif rgb_feature == "dinov2":
        if dinov2_extractor is None:
            raise ValueError("DINOv2 extractor is required when rgb_feature='dinov2'")
        rgb_feat = dinov2_extractor(rgb, grid)
    else:
        raise ValueError(f"Unknown rgb_feature={rgb_feature}")

    payload = {
        "rgb_feat": rgb_feat,
        "geo_feat": extract_xyz_features(xyz, grid),
        "patch_gt": patch_max(gt, grid),
        "image_label": np.array([sample.image_label], dtype=np.uint8),
    }
    np.savez_compressed(out, **payload)
    if payload_cache is not None:
        payload_cache[cache_key] = payload
    return payload


def save_feature_cache(
    sample: Sample,
    grid: int,
    cache_dir: Path,
    rgb_feature: str,
    dinov2_model: str,
    dinov2_image_size: int,
    rgb_feat: np.ndarray,
) -> None:
    rgb = np.array(Image.open(sample.rgb_path).convert("RGB"))
    xyz = read_xyz_tiff(sample.xyz_path)
    if sample.gt_path.exists():
        gt = np.array(Image.open(sample.gt_path).convert("L"))
    else:
        gt = np.zeros(rgb.shape[:2], dtype=np.uint8)
    payload = {
        "rgb_feat": rgb_feat,
        "geo_feat": extract_xyz_features(xyz, grid),
        "patch_gt": patch_max(gt, grid),
        "image_label": np.array([sample.image_label], dtype=np.uint8),
    }
    out = cache_path(cache_dir, sample, grid, rgb_feature, dinov2_model, dinov2_image_size)
    np.savez_compressed(out, **payload)


def required_samples_for_run(
    root: Path,
    categories: list[str],
    shots: list[int],
    seeds: list[int],
    max_test_per_type: int | None,
) -> list[Sample]:
    seen = {}
    for category in categories:
        train = list_samples(root, category, "train")
        train_good = [s for s in train if s.defect_type == "good"]
        for shot in shots:
            for seed in seeds:
                rng = np.random.default_rng(seed)
                ref_samples = [train_good[i] for i in rng.choice(len(train_good), size=shot, replace=False)]
                for sample in ref_samples:
                    seen[str(sample.rgb_path)] = sample

        test_samples = list_samples(root, category, "test")
        if max_test_per_type:
            limited = []
            for defect_type in sorted({s.defect_type for s in test_samples}):
                pool = [s for s in test_samples if s.defect_type == defect_type]
                limited.extend(pool[:max_test_per_type])
            test_samples = limited
        for sample in test_samples:
            seen[str(sample.rgb_path)] = sample
    return list(seen.values())


def precache_dinov2_features(
    samples: list[Sample],
    grid: int,
    cache_dir: Path,
    extractor: DINOv2RGBExtractor,
    dinov2_model: str,
    dinov2_image_size: int,
    batch_size: int,
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        s
        for s in samples
        if not cache_path(cache_dir, s, grid, "dinov2", dinov2_model, dinov2_image_size).exists()
    ]
    print(f"[precache] required={len(samples)} missing={len(missing)} batch_size={batch_size}")
    if not missing:
        return
    done = 0
    for start in range(0, len(missing), batch_size):
        batch_samples = missing[start : start + batch_size]
        rgbs = [np.array(Image.open(s.rgb_path).convert("RGB")) for s in batch_samples]
        rgb_feats = extractor.extract_batch(rgbs, grid)
        for sample, rgb_feat in zip(batch_samples, rgb_feats):
            save_feature_cache(
                sample,
                grid,
                cache_dir,
                "dinov2",
                dinov2_model,
                dinov2_image_size,
                rgb_feat,
            )
        done += len(batch_samples)
        print(f"[precache] {done}/{len(missing)}")


def missing_cache_samples(
    samples: list[Sample],
    grid: int,
    cache_dir: Path,
    rgb_feature: str,
    dinov2_model: str,
    dinov2_image_size: int,
) -> list[Sample]:
    return [
        s
        for s in samples
        if not cache_path(cache_dir, s, grid, rgb_feature, dinov2_model, dinov2_image_size).exists()
    ]


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(np.float32)


def topk_mean(scores: np.ndarray, ratio: float = 0.05) -> float:
    k = max(1, int(math.ceil(scores.size * ratio)))
    return float(np.partition(scores, scores.size - k)[-k:].mean())


def fpr_at_tpr(y_true: np.ndarray, scores: np.ndarray, target_tpr: float = 0.95) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.where(tpr >= target_tpr)[0]
    return float(fpr[idx[0]]) if len(idx) else 1.0


def metric_pack(y_img: list[int], s_img: list[float], y_patch: list[int], s_patch: list[float]) -> dict[str, float]:
    yi = np.asarray(y_img, dtype=np.uint8)
    si = np.asarray(s_img, dtype=np.float32)
    yp = np.asarray(y_patch, dtype=np.uint8)
    sp = np.asarray(s_patch, dtype=np.float32)
    good_patch_scores = sp[yp == 0]
    return {
        "i_auroc": float(roc_auc_score(yi, si)) if len(np.unique(yi)) > 1 else float("nan"),
        "p_auroc": float(roc_auc_score(yp, sp)) if len(np.unique(yp)) > 1 else float("nan"),
        "i_fpr95": fpr_at_tpr(yi, si, 0.95),
        "p_fpr95": fpr_at_tpr(yp, sp, 0.95),
        "good_patch_p95": float(np.percentile(good_patch_scores, 95)) if good_patch_scores.size else float("nan"),
        "good_patch_mean": float(good_patch_scores.mean()) if good_patch_scores.size else float("nan"),
    }


def query_global(nn: NearestMemory, x: np.ndarray) -> np.ndarray:
    return nn.query(x).astype(np.float32)


def nn_self_scale(x: np.ndarray, percentile: float = 95.0) -> float:
    if x.shape[0] < 2:
        return 1.0
    nn = NearestNeighbors(metric="euclidean").fit(x)
    k = min(2, x.shape[0])
    dist = nn.kneighbors(x, n_neighbors=k, return_distance=True)[0]
    vals = dist[:, -1]
    scale = float(np.percentile(vals, percentile))
    return max(scale, 1e-6)


def region_self_scales(x: np.ndarray, assignments: np.ndarray, n_regions: int, fallback: float) -> dict[int, float]:
    scales = {}
    for rid in range(n_regions):
        idx = np.where(assignments == rid)[0]
        scales[rid] = nn_self_scale(x[idx]) if idx.size >= 2 else fallback
    return scales


def position_region_assignments(grid: int, n_regions: int) -> np.ndarray:
    pos = patch_positions(grid)
    side = int(round(math.sqrt(n_regions)))
    if side * side == n_regions:
        yy = (pos[:, 0] * side).astype(int).clip(0, side - 1)
        xx = (pos[:, 1] * side).astype(int).clip(0, side - 1)
        return (yy * side + xx).astype(np.int64)
    return KMeans(n_clusters=n_regions, random_state=0, n_init=10).fit_predict(pos)


def random_position_region_assignments(grid: int, n_regions: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 100_003)
    return rng.integers(0, n_regions, size=grid * grid, dtype=np.int64)


class NearestMemory:
    def __init__(self, ref: np.ndarray, device: str = "auto", batch_size: int = 4096):
        self.ref_np = np.ascontiguousarray(ref.astype(np.float32, copy=False))
        self.batch_size = batch_size
        self.torch = None
        self.ref_t = None
        if device != "numpy":
            try:
                import torch

                resolved = device
                if device == "auto":
                    resolved = "cuda" if torch.cuda.is_available() else "cpu"
                if resolved == "cuda" and not torch.cuda.is_available():
                    resolved = "cpu"
                if resolved == "cuda":
                    self.torch = torch
                    self.device = torch.device(resolved)
                    self.ref_t = torch.as_tensor(self.ref_np, device=self.device)
            except Exception:
                self.torch = None
                self.ref_t = None
        self.ref_norm = np.sum(self.ref_np * self.ref_np, axis=1)

    def query(self, x: np.ndarray) -> np.ndarray:
        x_np = np.ascontiguousarray(x.astype(np.float32, copy=False))
        if self.ref_t is not None and self.torch is not None:
            outs = []
            with self.torch.inference_mode():
                for start in range(0, x_np.shape[0], self.batch_size):
                    chunk = self.torch.as_tensor(x_np[start : start + self.batch_size], device=self.device)
                    dist = self.torch.cdist(chunk, self.ref_t, p=2)
                    outs.append(dist.min(dim=1).values.detach().cpu().numpy().astype(np.float32))
            return np.concatenate(outs, axis=0)

        outs = []
        for start in range(0, x_np.shape[0], self.batch_size):
            chunk = x_np[start : start + self.batch_size]
            dist2 = np.sum(chunk * chunk, axis=1, keepdims=True) + self.ref_norm[None, :] - 2.0 * (chunk @ self.ref_np.T)
            outs.append(np.sqrt(np.maximum(dist2.min(axis=1), 0.0)).astype(np.float32))
        return np.concatenate(outs, axis=0)


def fit_region_memory(
    ref_rgb_z: np.ndarray,
    ref_geo_z: np.ndarray,
    ref_assign: np.ndarray,
    n_regions: int,
    normalize_residuals: bool,
    global_rgb_scale: float,
    global_geo_scale: float,
    distance_device: str,
    distance_batch_size: int,
) -> dict[str, object]:
    if normalize_residuals:
        rgb_scales = region_self_scales(ref_rgb_z, ref_assign, n_regions, global_rgb_scale)
        geo_scales = region_self_scales(ref_geo_z, ref_assign, n_regions, global_geo_scale)
    else:
        rgb_scales = {rid: 1.0 for rid in range(n_regions)}
        geo_scales = {rid: 1.0 for rid in range(n_regions)}

    rgb_nns = {}
    geo_nns = {}
    for rid in range(n_regions):
        idx = np.where(ref_assign == rid)[0]
        if idx.size >= 2:
            rgb_nns[rid] = NearestMemory(ref_rgb_z[idx], distance_device, distance_batch_size)
            geo_nns[rid] = NearestMemory(ref_geo_z[idx], distance_device, distance_batch_size)
    return {
        "rgb_nns": rgb_nns,
        "geo_nns": geo_nns,
        "rgb_scales": rgb_scales,
        "geo_scales": geo_scales,
    }


def query_region(
    region_nns: dict[int, NearestMemory],
    assignments: np.ndarray,
    x: np.ndarray,
    fallback_nn: NearestMemory,
    region_scales: dict[int, float] | None = None,
    fallback_scale: float = 1.0,
) -> np.ndarray:
    scores = np.empty(x.shape[0], dtype=np.float32)
    fallback_mask = np.ones(x.shape[0], dtype=bool)
    if assignments.ndim == 1:
        assignments = assignments[:, None]
    for rid, nn in region_nns.items():
        idx = np.where((assignments == rid).any(axis=1))[0]
        if idx.size == 0:
            continue
        candidate = nn.query(x[idx])
        scale = region_scales.get(rid, fallback_scale) if region_scales else 1.0
        candidate = candidate / max(scale, 1e-6)
        unset = fallback_mask[idx]
        scores[idx[unset]] = candidate[unset]
        scores[idx[~unset]] = np.minimum(scores[idx[~unset]], candidate[~unset])
        fallback_mask[idx] = False
    if fallback_mask.any():
        scores[fallback_mask] = query_global(fallback_nn, x[fallback_mask]) / max(fallback_scale, 1e-6)
    return scores


def run_one(
    root: Path,
    category: str,
    shot: int,
    seed: int,
    grid: int,
    k_regions: int,
    top_regions: int,
    normalize_residuals: bool,
    cache_dir: Path,
    rgb_feature: str,
    dinov2_extractor: DINOv2RGBExtractor | None,
    dinov2_model: str,
    dinov2_image_size: int,
    payload_cache: dict[str, dict[str, np.ndarray]] | None,
    distance_device: str,
    distance_batch_size: int,
    max_test_per_type: int | None,
) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    train = list_samples(root, category, "train")
    train_good = [s for s in train if s.defect_type == "good"]
    if len(train_good) < shot:
        raise ValueError(f"{category} has only {len(train_good)} good train samples, cannot use shot={shot}")
    ref_samples = [train_good[i] for i in rng.choice(len(train_good), size=shot, replace=False)]

    test_samples = list_samples(root, category, "test")
    if max_test_per_type:
        limited = []
        for defect_type in sorted({s.defect_type for s in test_samples}):
            pool = [s for s in test_samples if s.defect_type == defect_type]
            limited.extend(pool[:max_test_per_type])
        test_samples = limited

    ref_payloads = [
        load_or_extract(
            s,
            grid,
            cache_dir,
            rgb_feature,
            dinov2_extractor,
            dinov2_model,
            dinov2_image_size,
            payload_cache=payload_cache,
        )
        for s in ref_samples
    ]
    ref_rgb = np.concatenate([p["rgb_feat"] for p in ref_payloads], axis=0)
    ref_geo = np.concatenate([p["geo_feat"] for p in ref_payloads], axis=0)
    pos = np.tile(patch_positions(grid), (len(ref_samples), 1))

    rgb_mean, rgb_std = standardize_fit(ref_rgb)
    geo_mean, geo_std = standardize_fit(ref_geo)
    ref_rgb_z = standardize(ref_rgb, rgb_mean, rgb_std)
    ref_geo_z = standardize(ref_geo, geo_mean, geo_std)

    patch_pos = patch_positions(grid)
    region_source = np.concatenate([ref_rgb_z, ref_geo_z, pos * 2.0], axis=1)
    n_regions = min(k_regions, max(2, ref_rgb_z.shape[0] // 8))
    kmeans = KMeans(n_clusters=n_regions, random_state=seed, n_init=10)
    ref_assign_kmeans = kmeans.fit_predict(region_source)
    pos_assign_one = position_region_assignments(grid, n_regions)
    rand_assign_one = random_position_region_assignments(grid, n_regions, seed)
    ref_assign_position = np.tile(pos_assign_one, len(ref_samples))
    ref_assign_random = np.tile(rand_assign_one, len(ref_samples))

    global_rgb_nn = NearestMemory(ref_rgb_z, distance_device, distance_batch_size)
    global_geo_nn = NearestMemory(ref_geo_z, distance_device, distance_batch_size)
    if normalize_residuals:
        global_rgb_scale = nn_self_scale(ref_rgb_z)
        global_geo_scale = nn_self_scale(ref_geo_z)
    else:
        global_rgb_scale = 1.0
        global_geo_scale = 1.0
    region_memories = {
        "region_kmeans": fit_region_memory(
            ref_rgb_z,
            ref_geo_z,
            ref_assign_kmeans,
            n_regions,
            normalize_residuals,
            global_rgb_scale,
            global_geo_scale,
            distance_device,
            distance_batch_size,
        ),
        "region_position": fit_region_memory(
            ref_rgb_z,
            ref_geo_z,
            ref_assign_position,
            n_regions,
            normalize_residuals,
            global_rgb_scale,
            global_geo_scale,
            distance_device,
            distance_batch_size,
        ),
        "region_random": fit_region_memory(
            ref_rgb_z,
            ref_geo_z,
            ref_assign_random,
            n_regions,
            normalize_residuals,
            global_rgb_scale,
            global_geo_scale,
            distance_device,
            distance_batch_size,
        ),
    }

    test_payloads = [
        load_or_extract(
            sample,
            grid,
            cache_dir,
            rgb_feature,
            dinov2_extractor,
            dinov2_model,
            dinov2_image_size,
            payload_cache=payload_cache,
        )
        for sample in test_samples
    ]
    n_test = len(test_payloads)
    patches_per_image = grid * grid
    test_rgb_z = standardize(np.concatenate([p["rgb_feat"] for p in test_payloads], axis=0), rgb_mean, rgb_std)
    test_geo_z = standardize(np.concatenate([p["geo_feat"] for p in test_payloads], axis=0), geo_mean, geo_std)
    patch_gt = np.concatenate([p["patch_gt"].astype(np.uint8) for p in test_payloads], axis=0)
    image_labels = [int(p["image_label"][0]) for p in test_payloads]

    pos_test = np.tile(patch_positions(grid), (n_test, 1))
    region_x = np.concatenate([test_rgb_z, test_geo_z, pos_test * 2.0], axis=1)
    region_dist = kmeans.transform(region_x)
    assignments_by_variant = {
        "region_kmeans": np.argsort(region_dist, axis=1)[:, : max(1, min(top_regions, n_regions))],
        "region_position": np.tile(pos_assign_one, n_test),
        "region_random": np.tile(rand_assign_one, n_test),
    }

    rgb_global = query_global(global_rgb_nn, test_rgb_z) / max(global_rgb_scale, 1e-6)
    geo_global = query_global(global_geo_nn, test_geo_z) / max(global_geo_scale, 1e-6)
    scores_by_name = {
        "rgb_global": rgb_global,
        "geo_global": geo_global,
        "dual_global_avg": 0.5 * (rgb_global + geo_global),
    }
    for variant, memory in region_memories.items():
        assign = assignments_by_variant[variant]
        rgb_region = query_region(
            memory["rgb_nns"],
            assign,
            test_rgb_z,
            global_rgb_nn,
            region_scales=memory["rgb_scales"],
            fallback_scale=global_rgb_scale,
        )
        geo_region = query_region(
            memory["geo_nns"],
            assign,
            test_geo_z,
            global_geo_nn,
            region_scales=memory["geo_scales"],
            fallback_scale=global_geo_scale,
        )
        scores_by_name[f"rgb_{variant}"] = rgb_region
        scores_by_name[f"geo_{variant}"] = geo_region
        scores_by_name[f"dual_{variant}_avg"] = 0.5 * (rgb_region + geo_region)

    rows = []
    for name, scores in scores_by_name.items():
        score_grid = scores.reshape(n_test, patches_per_image)
        image_scores = [topk_mean(score_grid[i]) for i in range(n_test)]
        metrics = metric_pack(image_labels, image_scores, patch_gt.tolist(), scores.astype(float).tolist())
        modality, method = name.split("_", 1)
        rows.append(
            {
                "category": category,
                "shot": shot,
                "seed": seed,
                "grid": grid,
                "k_regions": n_regions,
                "top_regions": top_regions,
                "normalize_residuals": int(normalize_residuals),
                "rgb_feature": rgb_feature,
                "dinov2_model": dinov2_model if rgb_feature == "dinov2" else "",
                "dinov2_image_size": dinov2_image_size if rgb_feature == "dinov2" else 0,
                "modality": modality,
                "method": method,
                "reference_samples": ";".join(s.sample_id for s in ref_samples),
                "test_images": len(test_samples),
                **metrics,
            }
        )
    return rows


def write_summary(rows: list[dict[str, object]], out_dir: Path) -> None:
    csv_path = out_dir / "region_residual_probe_results.csv"
    fields = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}
    for row in rows:
        key = (row["modality"], row["method"])
        grouped.setdefault(key, []).append(row)

    residual_mode = "region-normalized" if int(rows[0].get("normalize_residuals", 0)) else "raw"
    rgb_feature = rows[0].get("rgb_feature", "handcrafted")
    dino_desc = ""
    if rgb_feature == "dinov2":
        dino_desc = f" DINOv2 model: {rows[0].get('dinov2_model')}, image size: {rows[0].get('dinov2_image_size')}."
    lines = [
        "# Region-Conditioned Residual Probe",
        "",
        f"This diagnostic compares global memory residuals with region-conditioned memory residuals using the same few-shot normal references and the same RGB/XYZ patch tokens. RGB feature: {rgb_feature}.{dino_desc} Residual mode: {residual_mode}.",
        "",
        "## Mean Across Categories And Seeds",
        "",
        "| Modality | Method | I-AUROC | P-AUROC | I-FPR@95TPR | P-FPR@95TPR | Good Patch P95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(grouped):
        vals = grouped[key]
        def mean_metric(name: str) -> float:
            arr = np.array([float(v[name]) for v in vals], dtype=np.float32)
            return float(np.nanmean(arr))

        lines.append(
            f"| {key[0]} | {key[1]} | {mean_metric('i_auroc'):.4f} | {mean_metric('p_auroc'):.4f} | "
            f"{mean_metric('i_fpr95'):.4f} | {mean_metric('p_fpr95'):.4f} | {mean_metric('good_patch_p95'):.4f} |"
        )

    lines.extend(["", "## Per-Category / Seed Rows", ""])
    lines.append("| Category | Shot | Seed | Modality | Method | I-AUROC | P-AUROC | I-FPR@95TPR | P-FPR@95TPR |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['category']} | {row['shot']} | {row['seed']} | {row['modality']} | {row['method']} | "
            f"{float(row['i_auroc']):.4f} | {float(row['p_auroc']):.4f} | {float(row['i_fpr95']):.4f} | {float(row['p_fpr95']):.4f} |"
        )
    (out_dir / "region_residual_probe_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path(r"D:\LAAAAAB\LAB-Paper\Paper-2\data\mvtec_3d\mvtec_3d_anomaly_detection"))
    parser.add_argument("--categories", nargs="+", default=["bagel", "cable_gland", "cookie", "dowel"])
    parser.add_argument("--shots", nargs="+", type=int, default=[4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--grid", type=int, default=32)
    parser.add_argument("--k-regions", type=int, default=16)
    parser.add_argument("--top-regions", type=int, default=2)
    parser.add_argument("--normalize-residuals", action="store_true")
    parser.add_argument("--rgb-feature", choices=["handcrafted", "dinov2"], default="handcrafted")
    parser.add_argument("--dinov2-model", default="facebook/dinov2-small")
    parser.add_argument("--dinov2-image-size", type=int, default=224)
    parser.add_argument("--dinov2-batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--distance-device", default="auto", choices=["auto", "cuda", "cpu", "numpy"])
    parser.add_argument("--distance-batch-size", type=int, default=4096)
    parser.add_argument("--max-test-per-type", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/region_residual_probe"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.cache_dir if args.cache_dir is not None else args.out_dir / "feature_cache"
    dinov2_extractor = None
    if args.rgb_feature == "dinov2":
        samples = required_samples_for_run(
            args.data_root,
            args.categories,
            args.shots,
            args.seeds,
            args.max_test_per_type,
        )
        missing = missing_cache_samples(
            samples,
            args.grid,
            cache_dir,
            "dinov2",
            args.dinov2_model,
            args.dinov2_image_size,
        )
        print(f"[precache] required={len(samples)} missing={len(missing)} batch_size={args.dinov2_batch_size}")
        if missing:
            print(f"[setup] loading {args.dinov2_model} on device={args.device}")
            dinov2_extractor = DINOv2RGBExtractor(args.dinov2_model, args.dinov2_image_size, args.device)
            precache_dinov2_features(
                samples,
                args.grid,
                cache_dir,
                dinov2_extractor,
                args.dinov2_model,
                args.dinov2_image_size,
                args.dinov2_batch_size,
            )
        else:
            print(f"[setup] using cached DINOv2 features from {cache_dir}")
    all_rows = []
    payload_cache = {}
    for category in args.categories:
        for shot in args.shots:
            for seed in args.seeds:
                print(f"[run] category={category} shot={shot} seed={seed}")
                rows = run_one(
                    root=args.data_root,
                    category=category,
                    shot=shot,
                    seed=seed,
                    grid=args.grid,
                    k_regions=args.k_regions,
                    top_regions=args.top_regions,
                    normalize_residuals=args.normalize_residuals,
                    cache_dir=cache_dir,
                    rgb_feature=args.rgb_feature,
                    dinov2_extractor=dinov2_extractor,
                    dinov2_model=args.dinov2_model,
                    dinov2_image_size=args.dinov2_image_size,
                    payload_cache=payload_cache,
                    distance_device=args.distance_device,
                    distance_batch_size=args.distance_batch_size,
                    max_test_per_type=args.max_test_per_type,
                )
                all_rows.extend(rows)

    write_summary(all_rows, args.out_dir)
    meta = {
        "data_root": str(args.data_root),
        "categories": args.categories,
        "shots": args.shots,
        "seeds": args.seeds,
        "grid": args.grid,
        "k_regions": args.k_regions,
        "top_regions": args.top_regions,
        "normalize_residuals": args.normalize_residuals,
        "rgb_feature": args.rgb_feature,
        "dinov2_model": args.dinov2_model if args.rgb_feature == "dinov2" else None,
        "dinov2_image_size": args.dinov2_image_size if args.rgb_feature == "dinov2" else None,
        "dinov2_batch_size": args.dinov2_batch_size if args.rgb_feature == "dinov2" else None,
        "device": args.device,
        "distance_device": args.distance_device,
        "distance_batch_size": args.distance_batch_size,
        "max_test_per_type": args.max_test_per_type,
        "cache_dir": str(cache_dir),
    }
    (args.out_dir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[done] wrote {args.out_dir / 'region_residual_probe_summary.md'}")


if __name__ == "__main__":
    main()
