from __future__ import annotations

"""
Strict DINOv2 cached patch-token loader for FG-TREM Workflow 6.2.

When ``rgb_source=dinov2_cached`` this module refuses to silently fall back to
RGB patch statistics. It also reorders tokens by sample id and records any
explicit grid resize needed to match the active patch grid.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from modules.patch_to_pixel_projector import resize_float_map


@dataclass(frozen=True)
class DINOv2TokenLoaderConfig:
    cache_path: Path
    target_patch_grid: tuple[int, int] | int = (16, 16)
    token_dim: int | None = None
    rgb_source: str = "dinov2_cached"
    allow_patch_rgb_fallback: bool = False
    token_key: str = "tokens"


@dataclass
class DINOv2TokenLoadResult:
    tokens: np.ndarray
    cache_exists: bool
    cache_path: str
    used_cached_token: bool
    fallback_used: bool
    token_shape_original: tuple[int, ...]
    token_shape: tuple[int, ...]
    token_dtype: str
    source_patch_grid: tuple[int, int]
    target_patch_grid: tuple[int, int]
    feature_dim: int
    sample_ids_requested: list[str]
    sample_ids_loaded: list[str]
    category_ids_requested: list[str]
    category_ids_loaded: list[str]
    sample_id_aligned: bool
    category_id_aligned: bool
    grid_aligned: bool
    resize_method: str
    warnings: list[str]

    def check_row(self) -> dict[str, Any]:
        return {
            "cache_exists": self.cache_exists,
            "cache_path": self.cache_path,
            "used_cached_token": self.used_cached_token,
            "fallback_used": self.fallback_used,
            "token_shape_original": "x".join(map(str, self.token_shape_original)),
            "token_shape": "x".join(map(str, self.token_shape)),
            "token_dtype": self.token_dtype,
            "source_patch_grid": f"{self.source_patch_grid[0]}x{self.source_patch_grid[1]}",
            "target_patch_grid": f"{self.target_patch_grid[0]}x{self.target_patch_grid[1]}",
            "feature_dim": self.feature_dim,
            "sample_id_aligned": self.sample_id_aligned,
            "category_id_aligned": self.category_id_aligned,
            "grid_aligned": self.grid_aligned,
            "resize_method": self.resize_method,
            "warnings": "; ".join(self.warnings),
        }

    def source_check_text(self) -> str:
        lines = [
            "Workflow 6.2 RGB source check",
            f"DINOv2 cached token used: {str(self.used_cached_token).lower()}",
            f"patch_rgb_stats fallback used: {str(self.fallback_used).lower()}",
            f"cache exists: {str(self.cache_exists).lower()}",
            f"cache path: {self.cache_path}",
            f"token shape: {'x'.join(map(str, self.token_shape))}",
            f"token dtype: {self.token_dtype}",
            f"token patch grid: {self.source_patch_grid[0]}x{self.source_patch_grid[1]} -> {self.target_patch_grid[0]}x{self.target_patch_grid[1]}",
            f"feature dimension: {self.feature_dim}",
            f"sample id aligned: {str(self.sample_id_aligned).lower()}",
            f"category id aligned: {str(self.category_id_aligned).lower()}",
            f"resize method: {self.resize_method}",
        ]
        if self.warnings:
            lines.append("warnings: " + "; ".join(self.warnings))
        return "\n".join(lines)


class DINOv2TokenLoader:
    def __init__(self, config: DINOv2TokenLoaderConfig) -> None:
        self.config = config

    def load(self, sample_ids: list[str], category_ids: list[str] | None = None) -> DINOv2TokenLoadResult:
        cfg = self.config
        path = Path(cfg.cache_path)
        target_grid = normalize_grid(cfg.target_patch_grid)
        if cfg.rgb_source == "dinov2_cached" and cfg.allow_patch_rgb_fallback:
            raise ValueError("rgb_source=dinov2_cached cannot allow patch_rgb_stats fallback.")
        if not path.exists():
            if cfg.allow_patch_rgb_fallback:
                raise FileNotFoundError(f"DINOv2 cache missing at {path}; patch_rgb_stats fallback is not implemented here.")
            raise FileNotFoundError(f"DINOv2 cache not found: {path}. Generate DINOv2 patch-token cache before running Workflow 6.2.")

        if path.is_dir():
            requested_categories = list(category_ids or ["" for _ in sample_ids])
            raw = load_directory_payload(path, list(sample_ids), requested_categories)
        else:
            raw = load_cache_payload(path, cfg.token_key)
            requested_categories = list(category_ids or ["" for _ in sample_ids])
        tokens = raw["tokens"]
        original_shape = tuple(tokens.shape)
        source_grid = infer_source_grid(tokens, raw.get("patch_grid"), target_grid)
        tokens = coerce_token_grid(tokens, source_grid)
        cache_sample_ids = string_list(raw.get("sample_ids"), default_count=tokens.shape[0], prefix="cache_index")
        cache_category_ids = string_list(raw.get("category_ids"), default_count=tokens.shape[0], prefix="")

        tokens, loaded_samples, loaded_categories, sample_aligned, category_aligned, warnings = align_by_sample_id(
            tokens,
            cache_sample_ids,
            cache_category_ids,
            list(sample_ids),
            requested_categories,
        )
        resize_method = "none"
        grid_aligned = source_grid == target_grid
        if not grid_aligned:
            tokens = resize_token_grid(tokens, target_grid)
            resize_method = "bilinear_per_channel"
        if cfg.token_dim is not None:
            tokens = ensure_dim(tokens, int(cfg.token_dim))

        tokens = np.nan_to_num(tokens.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return DINOv2TokenLoadResult(
            tokens=tokens,
            cache_exists=True,
            cache_path=str(path),
            used_cached_token=True,
            fallback_used=False,
            token_shape_original=original_shape,
            token_shape=tuple(tokens.shape),
            token_dtype=str(tokens.dtype),
            source_patch_grid=source_grid,
            target_patch_grid=target_grid,
            feature_dim=int(tokens.shape[-1]),
            sample_ids_requested=list(sample_ids),
            sample_ids_loaded=loaded_samples,
            category_ids_requested=requested_categories,
            category_ids_loaded=loaded_categories,
            sample_id_aligned=sample_aligned,
            category_id_aligned=category_aligned,
            grid_aligned=grid_aligned,
            resize_method=resize_method,
            warnings=warnings,
        )


def load_cache_payload(path: Path, token_key: str) -> dict[str, Any]:
    if path.suffix.lower() == ".npy":
        return {"tokens": np.load(path)}
    payload = np.load(path, allow_pickle=True)
    if token_key in payload:
        tokens = payload[token_key]
    elif "z_rgb" in payload:
        tokens = payload["z_rgb"]
    elif "patch_tokens" in payload:
        tokens = payload["patch_tokens"]
    elif "rgb_feat" in payload:
        tokens = payload["rgb_feat"]
    else:
        raise KeyError(f"No token array found in {path}; expected '{token_key}', 'z_rgb', 'patch_tokens', or 'rgb_feat'.")
    out: dict[str, Any] = {"tokens": np.asarray(tokens)}
    for key in ("sample_ids", "category_ids", "patch_grid"):
        if key in payload:
            out[key] = payload[key]
    return out


def load_directory_payload(path: Path, sample_ids: list[str], category_ids: list[str]) -> dict[str, Any]:
    tokens = []
    loaded_ids = []
    loaded_categories = []
    for sid, category in zip(sample_ids, category_ids):
        sample_path = find_sample_cache_file(path, sid, category)
        payload = load_cache_payload(sample_path, "tokens")
        arr = np.asarray(payload["tokens"], dtype=np.float32)
        tokens.append(arr)
        loaded_ids.append(sid)
        loaded_categories.append(category)
    if not tokens:
        raise FileNotFoundError(f"No per-sample DINOv2 token files found in {path}")
    first = coerce_token_grid(tokens[0], infer_source_grid(tokens[0], None, (16, 16)))
    source_grid = first.shape[1:3]
    coerced = [first]
    for arr in tokens[1:]:
        coerced.append(coerce_token_grid(arr, infer_source_grid(arr, None, source_grid)))
    stacked = np.concatenate(coerced, axis=0)
    return {
        "tokens": stacked,
        "sample_ids": np.asarray(loaded_ids),
        "category_ids": np.asarray(loaded_categories),
        "patch_grid": np.asarray(source_grid, dtype=np.int64),
    }


def find_sample_cache_file(path: Path, sample_id: str, category: str) -> Path:
    parts = [part for part in str(sample_id).replace("\\", "/").split("/") if part]
    candidates: list[str] = []
    if len(parts) >= 4:
        candidates.append("_".join([parts[-4], parts[-3], parts[-2], parts[-1]]) + "_*.npz")
    if len(parts) >= 3 and category:
        candidates.append("_".join([category, parts[-3], parts[-2], parts[-1]]) + "_*.npz")
    if len(parts) >= 1 and category:
        candidates.append(f"{category}_*_{parts[-1]}_*.npz")
    if len(parts) >= 1:
        candidates.append(f"*_{parts[-1]}_*.npz")
    for pattern in candidates:
        matches = sorted(path.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No DINOv2 per-sample cache file found for sample_id={sample_id!r} in {path}")


def align_by_sample_id(
    tokens: np.ndarray,
    cache_sample_ids: list[str],
    cache_category_ids: list[str],
    requested_sample_ids: list[str],
    requested_category_ids: list[str],
) -> tuple[np.ndarray, list[str], list[str], bool, bool, list[str]]:
    warnings: list[str] = []
    if len(cache_sample_ids) != tokens.shape[0]:
        raise ValueError(f"cache sample id count {len(cache_sample_ids)} does not match token count {tokens.shape[0]}")
    lookup = {sid: idx for idx, sid in enumerate(cache_sample_ids)}
    if all(sid in lookup for sid in requested_sample_ids):
        order = [lookup[sid] for sid in requested_sample_ids]
        sample_aligned = [cache_sample_ids[idx] for idx in order] == requested_sample_ids
    else:
        missing = [sid for sid in requested_sample_ids if sid not in lookup]
        if missing:
            alt_lookup = {sid.split("/")[-1]: idx for idx, sid in enumerate(cache_sample_ids)}
            if all(sid.split("/")[-1] in alt_lookup for sid in requested_sample_ids):
                order = [alt_lookup[sid.split("/")[-1]] for sid in requested_sample_ids]
                warnings.append("sample ids matched by basename fallback after exact composite id miss")
                sample_aligned = True
            else:
                raise KeyError(f"DINOv2 cache is missing sample ids: {missing[:5]}")
        else:
            order = list(range(len(requested_sample_ids)))
            sample_aligned = False
            warnings.append("sample id mapping unavailable; array order was used")
    loaded_samples = [cache_sample_ids[idx] for idx in order]
    loaded_categories = [cache_category_ids[idx] if idx < len(cache_category_ids) else "" for idx in order]
    category_aligned = True
    for req, got in zip(requested_category_ids, loaded_categories):
        if req and got and req != got:
            category_aligned = False
            warnings.append(f"category mismatch requested={req} loaded={got}")
    return tokens[order], loaded_samples, loaded_categories, sample_aligned, category_aligned, warnings


def infer_source_grid(tokens: np.ndarray, patch_grid: Any, target_grid: tuple[int, int]) -> tuple[int, int]:
    arr = np.asarray(tokens)
    if patch_grid is not None:
        grid_arr = np.asarray(patch_grid).reshape(-1)
        if grid_arr.size >= 2:
            return int(grid_arr[0]), int(grid_arr[1])
        if grid_arr.size == 1:
            return int(grid_arr[0]), int(grid_arr[0])
    if arr.ndim == 4:
        return int(arr.shape[1]), int(arr.shape[2])
    if arr.ndim == 3:
        side = int(round(np.sqrt(arr.shape[1])))
        if side * side == arr.shape[1]:
            return side, side
    return target_grid


def coerce_token_grid(tokens: np.ndarray, source_grid: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.ndim == 4:
        return arr
    if arr.ndim == 3:
        gh, gw = source_grid
        if arr.shape[1] != gh * gw:
            raise ValueError(f"token patch count {arr.shape[1]} does not match patch_grid {gh}x{gw}")
        return arr.reshape(arr.shape[0], gh, gw, arr.shape[-1])
    if arr.ndim == 2:
        gh, gw = source_grid
        if arr.shape[0] != gh * gw:
            raise ValueError(f"single-sample token count {arr.shape[0]} does not match patch_grid {gh}x{gw}")
        return arr.reshape(1, gh, gw, arr.shape[-1])
    raise ValueError(f"tokens must be [N,H,W,C], [N,P,C], or [P,C], got {arr.shape}")


def resize_token_grid(tokens: np.ndarray, target_grid: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(tokens, dtype=np.float32)
    gh, gw = int(target_grid[0]), int(target_grid[1])
    out = np.zeros((arr.shape[0], gh, gw, arr.shape[-1]), dtype=np.float32)
    for idx in range(arr.shape[0]):
        for ch in range(arr.shape[-1]):
            out[idx, ..., ch] = resize_float_map(arr[idx, ..., ch], (gh, gw))
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def ensure_dim(tokens: np.ndarray, token_dim: int) -> np.ndarray:
    arr = np.asarray(tokens, dtype=np.float32)
    if arr.shape[-1] == token_dim:
        return arr
    if arr.shape[-1] > token_dim:
        return arr[..., :token_dim].astype(np.float32)
    pad = np.zeros(arr.shape[:-1] + (token_dim - arr.shape[-1],), dtype=np.float32)
    return np.concatenate([arr, pad], axis=-1).astype(np.float32)


def normalize_grid(grid: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(grid, int):
        return int(grid), int(grid)
    return int(grid[0]), int(grid[1])


def string_list(values: Any, default_count: int, prefix: str) -> list[str]:
    if values is None:
        return [f"{prefix}{idx}" if prefix else "" for idx in range(default_count)]
    arr = np.asarray(values)
    out = []
    for item in arr.reshape(-1).tolist():
        if isinstance(item, bytes):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))
    return out


def result_to_dict(result: DINOv2TokenLoadResult) -> dict[str, Any]:
    data = asdict(result)
    data.pop("tokens", None)
    return data
