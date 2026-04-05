from __future__ import annotations

import math
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import normalized_mutual_info_score

from src.engine import move_batch_to_device


DEFAULT_STOPWORDS = {
    "a",
    "and",
    "the",
    "to",
    "go",
}

WORDCLOUD_WIDTH = 1400
WORDCLOUD_HEIGHT = 850
WORDCLOUD_TITLE_HEIGHT = 72
WORDCLOUD_MARGIN = 12
RESAMPLING = getattr(Image, "Resampling", Image)


def tokenize_instruction(text: str, stopwords: set[str]) -> list[str]:
    tokens = re.findall(r"[a-z]+", text.lower())
    return [token for token in tokens if token not in stopwords]


def shorten_label(text: str, max_length: int = 32) -> str:
    text = str(text)
    if len(text) <= max_length:
        return text
    return text[: max_length - 3] + "..."


def find_font_path() -> str:
    for name in ("DejaVu Sans Mono", "DejaVu Sans"):
        path = font_manager.findfont(name, fallback_to_default=True)
        if path:
            return path
    raise RuntimeError("No usable font found for wordcloud rendering.")


FONT_PATH = find_font_path()


@torch.no_grad()
def collect_analysis_outputs(
    model,
    dataloader,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[str, np.ndarray | str]:
    model.eval()
    collected_indices = []
    collected_soft_assignments = []
    collected_token_posteriors = []
    collected_token_masks = []
    analysis_view_name = "native_hard_code"
    analysis_projection = "native_hard_code"

    for batch_index, batch in enumerate(dataloader, start=1):
        _, states, actions, mask = move_batch_to_device(batch, device)
        analysis_view = model.collect_analysis_view(states, actions, mask)
        indices = analysis_view["code_indices"]
        collected_indices.append(indices.detach().cpu().numpy())

        soft_assignments = analysis_view.get("soft_assignments")
        if isinstance(soft_assignments, torch.Tensor):
            collected_soft_assignments.append(soft_assignments.detach().cpu().numpy())

        token_posteriors = analysis_view.get("token_posteriors")
        if isinstance(token_posteriors, torch.Tensor):
            collected_token_posteriors.append(token_posteriors.detach().cpu().numpy())

        token_mask = analysis_view.get("token_mask")
        if isinstance(token_mask, torch.Tensor):
            collected_token_masks.append(token_mask.detach().cpu().numpy())

        analysis_view_name = str(analysis_view.get("analysis_view", analysis_view_name))
        analysis_projection = str(analysis_view.get("analysis_projection", analysis_projection))
        if max_batches is not None and batch_index >= max_batches:
            break

    if not collected_indices:
        return {
            "code_indices": np.empty((0,), dtype=np.int64),
            "analysis_view": analysis_view_name,
            "analysis_projection": analysis_projection,
        }

    payload: dict[str, np.ndarray | str] = {
        "code_indices": np.concatenate(collected_indices, axis=0).astype(np.int64),
        "analysis_view": analysis_view_name,
        "analysis_projection": analysis_projection,
    }
    if collected_soft_assignments:
        payload["soft_assignments"] = np.concatenate(collected_soft_assignments, axis=0).astype(np.float32)
    if collected_token_posteriors:
        payload["token_posteriors"] = np.concatenate(collected_token_posteriors, axis=0).astype(np.float32)
    if collected_token_masks:
        payload["token_mask"] = np.concatenate(collected_token_masks, axis=0).astype(np.float32)
    return payload


@torch.no_grad()
def collect_code_assignments(
    model,
    dataloader,
    device: torch.device,
    max_batches: int | None = None,
) -> np.ndarray:
    return collect_analysis_outputs(
        model=model,
        dataloader=dataloader,
        device=device,
        max_batches=max_batches,
    )["code_indices"]


def normalized_entropy(probabilities: np.ndarray) -> float:
    values = np.asarray(probabilities, dtype=np.float64)
    if len(values) <= 1:
        return 0.0
    total = values.sum()
    if total <= 0:
        return 0.0
    probs = values / total
    probs = probs[probs > 0]
    if len(probs) == 0:
        return 0.0
    entropy = -(probs * np.log(probs)).sum()
    return float(entropy / np.log(len(values)))


def safe_nmi(labels_a: Sequence, labels_b: Sequence) -> float:
    if len(labels_a) == 0 or len(labels_b) == 0:
        return 0.0
    if len(np.unique(labels_a)) <= 1 or len(np.unique(labels_b)) <= 1:
        return 0.0
    return float(normalized_mutual_info_score(labels_a, labels_b))


def weighted_code_purity(code_indices: np.ndarray, labels: Sequence[str], num_codes: int) -> float:
    total = 0
    weighted_sum = 0.0
    labels = np.asarray(labels)
    for code in range(num_codes):
        mask = code_indices == code
        count = int(mask.sum())
        if count == 0:
            continue
        total += count
        _, counts = np.unique(labels[mask], return_counts=True)
        weighted_sum += counts.max()
    return float(weighted_sum / total) if total > 0 else 0.0


def top_items(counter: Counter, limit: int) -> list[dict[str, float]]:
    items = []
    for item, value in counter.most_common(limit):
        if isinstance(value, float):
            items.append({"item": item, "score": float(value)})
        else:
            items.append({"item": item, "count": int(value)})
    return items


def build_word_statistics(
    code_indices: np.ndarray,
    langs: Sequence[str],
    num_codes: int,
    stopwords: set[str],
) -> tuple[list[Counter], Counter]:
    code_counters = [Counter() for _ in range(num_codes)]
    global_counter = Counter()

    for code, lang in zip(code_indices, langs):
        tokens = tokenize_instruction(str(lang), stopwords)
        code_counters[int(code)].update(tokens)
        global_counter.update(tokens)

    return code_counters, global_counter


def build_instruction_counters(
    code_indices: np.ndarray,
    langs: Sequence[str],
    num_codes: int,
) -> list[Counter]:
    code_instruction_counters = [Counter() for _ in range(num_codes)]
    for code, lang in zip(code_indices, langs):
        code_instruction_counters[int(code)][str(lang)] += 1
    return code_instruction_counters


def build_discriminative_word_statistics(code_counters: list[Counter], num_codes: int) -> list[Counter]:
    presence = Counter()
    for counter in code_counters:
        for word in counter:
            presence[word] += 1

    discriminative_counters = []
    for counter in code_counters:
        total = max(sum(counter.values()), 1)
        weighted = Counter()
        for word, count in counter.items():
            tf = count / total
            idf = math.log((1 + num_codes) / (1 + presence[word])) + 1.0
            weighted[word] = tf * idf
        discriminative_counters.append(weighted)
    return discriminative_counters


def build_word_matrix(code_counters: list[Counter], vocabulary: list[str]) -> np.ndarray:
    matrix = np.zeros((len(code_counters), len(vocabulary)), dtype=np.float32)
    for row, counter in enumerate(code_counters):
        for col, word in enumerate(vocabulary):
            matrix[row, col] = counter[word]
        row_sum = matrix[row].sum()
        if row_sum > 0:
            matrix[row] /= row_sum
    return matrix


def build_instruction_matrix_from_counters(
    code_instruction_counters: list[Counter],
    instruction_labels: list[str],
) -> np.ndarray:
    matrix = np.zeros((len(code_instruction_counters), len(instruction_labels)), dtype=np.float32)
    for row, counter in enumerate(code_instruction_counters):
        for col, instruction in enumerate(instruction_labels):
            matrix[row, col] = counter[instruction]
        row_sum = matrix[row].sum()
        if row_sum > 0:
            matrix[row] /= row_sum
    return matrix


def build_instruction_matrix(
    code_instruction_counters: list[Counter],
    top_k_instructions: int,
) -> tuple[np.ndarray, list[str]]:
    global_counter = Counter()
    for counter in code_instruction_counters:
        global_counter.update(counter)
    instruction_labels = [instr for instr, _ in global_counter.most_common(top_k_instructions)]
    matrix = build_instruction_matrix_from_counters(code_instruction_counters, instruction_labels)
    return matrix, instruction_labels


def build_per_code_instruction_heatmaps(
    code_instruction_counters: list[Counter],
    top_instructions_per_code: int,
) -> dict[str, dict[str, object]]:
    per_code_heatmaps: dict[str, dict[str, object]] = {}

    for code, counter in enumerate(code_instruction_counters):
        code_key = f"code_{code:02d}"
        top_labels = [instruction for instruction, _ in counter.most_common(top_instructions_per_code)]
        if not top_labels:
            per_code_heatmaps[code_key] = {
                "row_labels": [code_key],
                "col_labels": [],
                "matrix": np.zeros((1, 0), dtype=np.float32),
            }
            continue

        matrix = np.zeros((1, len(top_labels)), dtype=np.float32)
        total = max(sum(counter.values()), 1)
        for col, instruction in enumerate(top_labels):
            matrix[0, col] = counter[instruction] / total

        per_code_heatmaps[code_key] = {
            "row_labels": [code_key],
            "col_labels": top_labels,
            "matrix": matrix,
        }

    return per_code_heatmaps


def build_code_similarity_matrix(distribution_matrix: np.ndarray) -> np.ndarray:
    if distribution_matrix.size == 0:
        return np.zeros((0, 0), dtype=np.float32)

    norms = np.linalg.norm(distribution_matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    normalized = distribution_matrix / safe_norms
    return normalized @ normalized.T


def collect_instruction_entropy_stats(code_instruction_counters: list[Counter]) -> tuple[float, float]:
    entropies = []
    top_instruction_probs = []
    for counter in code_instruction_counters:
        counts = np.asarray(list(counter.values()), dtype=np.float32)
        if len(counts) == 0:
            continue
        entropies.append(normalized_entropy(counts))
        top_instruction_probs.append(float(counts.max() / counts.sum()))

    if not entropies:
        return 0.0, 0.0
    return float(np.mean(entropies)), float(np.mean(top_instruction_probs))


def effective_support_size_from_assignments(assignments: np.ndarray) -> float:
    values = np.asarray(assignments, dtype=np.float64)
    if values.size == 0:
        return 0.0
    denominator = np.square(values).sum(axis=-1)
    denominator = np.where(denominator > 0, denominator, 1.0)
    return float(np.mean(1.0 / denominator))


def build_soft_instruction_distribution(
    soft_assignments: np.ndarray,
    langs: Sequence[str],
    num_codes: int,
) -> tuple[np.ndarray, list[str]]:
    instruction_labels = sorted({str(lang) for lang in langs})
    if not instruction_labels:
        return np.zeros((num_codes, 0), dtype=np.float32), []

    label_to_index = {label: idx for idx, label in enumerate(instruction_labels)}
    matrix = np.zeros((num_codes, len(instruction_labels)), dtype=np.float32)
    for probs, lang in zip(soft_assignments, langs):
        matrix[:, label_to_index[str(lang)]] += np.asarray(probs, dtype=np.float32)

    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix = np.divide(matrix, np.where(row_sums > 0, row_sums, 1.0), dtype=np.float32)
    return matrix, instruction_labels


def within_chunk_token_agreement(
    token_posteriors: np.ndarray,
    token_mask: np.ndarray,
) -> float:
    if token_posteriors.size == 0 or token_mask.size == 0:
        return 0.0

    scores = []
    for chunk_probs, chunk_mask in zip(token_posteriors, token_mask):
        valid_probs = np.asarray(chunk_probs, dtype=np.float32)[np.asarray(chunk_mask).astype(bool)]
        if len(valid_probs) <= 1:
            continue
        norms = np.linalg.norm(valid_probs, axis=1, keepdims=True)
        normalized = valid_probs / np.where(norms > 0, norms, 1.0)
        similarity = normalized @ normalized.T
        offdiag = similarity[~np.eye(len(valid_probs), dtype=bool)]
        if len(offdiag) > 0:
            scores.append(float(offdiag.mean()))

    return float(np.mean(scores)) if scores else 0.0


def mean_top1_margin_from_assignments(assignments: np.ndarray) -> float:
    values = np.asarray(assignments, dtype=np.float32)
    if values.size == 0 or values.shape[-1] <= 1:
        return 0.0
    top2 = np.sort(np.partition(values, kth=-2, axis=-1)[..., -2:], axis=-1)
    return float(np.mean(top2[..., 1] - top2[..., 0]))


def make_palette(size: int) -> list[tuple[int, int, int]]:
    cmap = plt.get_cmap("viridis")
    values = np.linspace(0.15, 0.95, max(size, 1))
    return [
        tuple(int(channel * 255) for channel in cmap(value)[:3])
        for value in values
    ]


def render_word_image(word: str, font_size: int, color: tuple[int, int, int], vertical: bool) -> Image.Image:
    font = ImageFont.truetype(FONT_PATH, size=font_size)
    bbox = font.getbbox(word)
    width = max(1, bbox[2] - bbox[0]) + 12
    height = max(1, bbox[3] - bbox[1]) + 12
    image = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    draw = ImageDraw.Draw(image)
    draw.text((6 - bbox[0], 6 - bbox[1]), word, font=font, fill=color)
    if vertical:
        image = image.rotate(90, expand=True, resample=RESAMPLING.BICUBIC)
    return image


def intersects(rect: tuple[int, int, int, int], placed_rects: list[tuple[int, int, int, int]]) -> bool:
    x0, y0, x1, y1 = rect
    for px0, py0, px1, py1 in placed_rects:
        if not (x1 <= px0 or x0 >= px1 or y1 <= py0 or y0 >= py1):
            return True
    return False


def candidate_positions(
    width: int,
    height: int,
    text_width: int,
    text_height: int,
    rng: np.random.Generator,
) -> Iterable[tuple[int, int]]:
    cx = width / 2
    cy = WORDCLOUD_TITLE_HEIGHT + (height - WORDCLOUD_TITLE_HEIGHT) / 2

    for step in range(900):
        theta = 0.38 * step
        radius = 3.5 * theta
        jitter_x = float(rng.normal(0, 8))
        jitter_y = float(rng.normal(0, 8))
        x = int(cx + radius * math.cos(theta) + jitter_x - text_width / 2)
        y = int(cy + 0.75 * radius * math.sin(theta) + jitter_y - text_height / 2)
        yield x, y

    x_low = WORDCLOUD_MARGIN
    x_high = max(x_low + 1, width - text_width - WORDCLOUD_MARGIN)
    y_low = WORDCLOUD_TITLE_HEIGHT + WORDCLOUD_MARGIN
    y_high = max(y_low + 1, height - text_height - WORDCLOUD_MARGIN)
    for _ in range(300):
        yield (
            int(rng.integers(x_low, x_high)),
            int(rng.integers(y_low, y_high)),
        )


def save_message_panel(path: Path, title: str, message: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axis("off")
    ax.set_title(title, fontsize=16, pad=12)
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=14, transform=ax.transAxes)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_wordcloud(
    weights: dict[str, float],
    path: Path,
    title: str,
    max_words: int,
    seed: int = 0,
) -> None:
    items = sorted(weights.items(), key=lambda item: item[1], reverse=True)[:max_words]
    if not items:
        save_message_panel(path, title, "No words assigned")
        return

    values = np.asarray([value for _, value in items], dtype=np.float32)
    if float(values.max()) == float(values.min()):
        font_sizes = np.full(len(values), 90.0, dtype=np.float32)
    else:
        normalized = (values - values.min()) / (values.max() - values.min())
        font_sizes = 32.0 + normalized * 270.0

    image = Image.new("RGBA", (WORDCLOUD_WIDTH, WORDCLOUD_HEIGHT), (255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(FONT_PATH, size=24)
    title_bbox = title_font.getbbox(title)
    title_x = (WORDCLOUD_WIDTH - (title_bbox[2] - title_bbox[0])) // 2
    draw.text((title_x, 16), title, font=title_font, fill=(60, 60, 60))

    rng = np.random.default_rng(seed)
    colors = make_palette(len(items))
    placed_rects: list[tuple[int, int, int, int]] = []

    for rank, ((word, _), base_size) in enumerate(zip(items, font_sizes)):
        orientations = [False, True] if rank % 5 == 0 else [False]
        placed = False

        for shrink in range(8):
            current_size = max(18, int(base_size * (0.88 ** shrink)))
            for vertical in orientations:
                text_image = render_word_image(
                    word=word,
                    font_size=current_size,
                    color=colors[(rank * 7) % len(colors)],
                    vertical=vertical,
                )
                text_width, text_height = text_image.size

                if text_width >= WORDCLOUD_WIDTH - 2 * WORDCLOUD_MARGIN:
                    continue
                if text_height >= WORDCLOUD_HEIGHT - WORDCLOUD_TITLE_HEIGHT - 2 * WORDCLOUD_MARGIN:
                    continue

                for x, y in candidate_positions(
                    width=WORDCLOUD_WIDTH,
                    height=WORDCLOUD_HEIGHT,
                    text_width=text_width,
                    text_height=text_height,
                    rng=rng,
                ):
                    if x < WORDCLOUD_MARGIN or y < WORDCLOUD_TITLE_HEIGHT + WORDCLOUD_MARGIN:
                        continue
                    if x + text_width > WORDCLOUD_WIDTH - WORDCLOUD_MARGIN:
                        continue
                    if y + text_height > WORDCLOUD_HEIGHT - WORDCLOUD_MARGIN:
                        continue

                    rect = (
                        x - 6,
                        y - 6,
                        x + text_width + 6,
                        y + text_height + 6,
                    )
                    if intersects(rect, placed_rects):
                        continue

                    image.alpha_composite(text_image, dest=(x, y))
                    placed_rects.append(rect)
                    placed = True
                    break

                if placed:
                    break
            if placed:
                break

    image.convert("RGB").save(path)


def save_heatmap(
    matrix: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    title: str,
    path: Path,
    cmap: str = "YlGnBu",
) -> None:
    if matrix.size == 0 or len(row_labels) == 0 or len(col_labels) == 0:
        save_message_panel(path, title, "No assignments available")
        return

    height = max(3.4, 0.6 * len(row_labels) + 2)
    width = max(8, 0.45 * len(col_labels) + 3)
    fig, ax = plt.subplots(figsize=(width, height))
    sns.heatmap(
        matrix,
        cmap=cmap,
        ax=ax,
        xticklabels=[shorten_label(label) for label in col_labels],
        yticklabels=row_labels,
        cbar=True,
        square=False,
    )
    ax.set_title(title)
    ax.set_xlabel("")
    ax.set_ylabel("")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_usage_bar(usage_probs: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(usage_probs))
    ax.bar(x, usage_probs, color="#2b6cb0")
    ax.set_xticks(x)
    ax.set_xticklabels([f"code_{idx:02d}" for idx in x], rotation=45, ha="right")
    ax.set_ylabel("Usage Probability")
    ax.set_title("Overall Code Usage")
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def summarize_codebook_semantics(
    code_indices: np.ndarray,
    langs: Sequence[str],
    num_codes: int,
    stopwords: Iterable[str],
    top_k_words: int,
    top_k_instructions: int,
    top_words_per_code: int,
    top_instructions_per_code: int,
    soft_assignments: np.ndarray | None = None,
    analysis_view: str = "native_hard_code",
    analysis_projection: str = "native_hard_code",
    token_posteriors: np.ndarray | None = None,
    token_mask: np.ndarray | None = None,
) -> dict:
    stopword_set = DEFAULT_STOPWORDS | set(stopwords)
    langs = np.asarray(langs).astype(str)

    usage_counts = np.bincount(code_indices, minlength=num_codes).astype(np.int64)
    usage_probs = usage_counts / max(float(len(code_indices)), 1.0)

    code_counters, global_counter = build_word_statistics(code_indices, langs, num_codes, stopword_set)
    discriminative_counters = build_discriminative_word_statistics(code_counters, num_codes)
    code_instruction_counters = build_instruction_counters(code_indices, langs, num_codes)

    vocabulary = [word for word, _ in global_counter.most_common(top_k_words)]
    word_matrix = build_word_matrix(code_counters, vocabulary)
    instruction_matrix, instruction_labels = build_instruction_matrix(
        code_instruction_counters=code_instruction_counters,
        top_k_instructions=top_k_instructions,
    )
    per_code_instruction_heatmaps = build_per_code_instruction_heatmaps(
        code_instruction_counters=code_instruction_counters,
        top_instructions_per_code=top_instructions_per_code,
    )

    all_instruction_labels = sorted({instruction for counter in code_instruction_counters for instruction in counter})
    full_instruction_distribution = build_instruction_matrix_from_counters(
        code_instruction_counters=code_instruction_counters,
        instruction_labels=all_instruction_labels,
    )
    code_similarity_matrix = build_code_similarity_matrix(full_instruction_distribution)

    mean_instruction_entropy, mean_top_instruction_probability = collect_instruction_entropy_stats(
        code_instruction_counters
    )
    active_code_ratio = float((usage_counts > 0).mean())
    code_similarity_offdiag = (
        code_similarity_matrix[~np.eye(num_codes, dtype=bool)] if num_codes > 1 else np.array([])
    )

    per_code_summary = {}
    for code in range(num_codes):
        code_key = f"code_{code:02d}"
        counts = np.asarray(list(code_instruction_counters[code].values()), dtype=np.float32)
        dominant_instruction_probability = float(counts.max() / counts.sum()) if len(counts) else 0.0
        per_code_summary[code_key] = {
            "usage_count": int(usage_counts[code]),
            "usage_probability": float(usage_probs[code]),
            "instruction_entropy": normalized_entropy(counts) if len(counts) else 0.0,
            "dominant_instruction_probability": dominant_instruction_probability,
            "top_words": top_items(code_counters[code], top_words_per_code),
            "top_exclusive_words": top_items(discriminative_counters[code], top_words_per_code),
            "top_instructions": top_items(code_instruction_counters[code], top_instructions_per_code),
        }

    metrics = {
        "active_code_ratio": active_code_ratio,
        "dead_code_ratio": 1.0 - active_code_ratio,
        "usage_entropy": normalized_entropy(usage_probs),
        "max_usage_probability": float(usage_probs.max()) if len(usage_probs) else 0.0,
        "instruction_nmi": safe_nmi(langs, code_indices),
        "instruction_purity": weighted_code_purity(code_indices, langs, num_codes),
        "mean_instruction_entropy": mean_instruction_entropy,
        "mean_top_instruction_probability": mean_top_instruction_probability,
        "mean_offdiag_code_similarity": float(code_similarity_offdiag.mean()) if len(code_similarity_offdiag) else 0.0,
    }

    native_soft_metrics = {}
    if (
        soft_assignments is not None
        and len(soft_assignments) == len(code_indices)
        and analysis_view != "native_hard_code"
    ):
        soft_assignments = np.asarray(soft_assignments, dtype=np.float32)
        soft_usage_probs = soft_assignments.mean(axis=0) if len(soft_assignments) else np.zeros((num_codes,), dtype=np.float32)
        soft_instruction_distribution, _ = build_soft_instruction_distribution(
            soft_assignments=soft_assignments,
            langs=langs,
            num_codes=num_codes,
        )
        soft_code_similarity_matrix = build_code_similarity_matrix(soft_instruction_distribution)
        soft_offdiag = (
            soft_code_similarity_matrix[~np.eye(num_codes, dtype=bool)] if num_codes > 1 else np.array([])
        )

        per_sample_entropy = [normalized_entropy(sample_probs) for sample_probs in soft_assignments]
        native_soft_metrics = {
            "mean_posterior_entropy": float(np.mean(per_sample_entropy)) if per_sample_entropy else 0.0,
            "mean_top1_probability": float(np.max(soft_assignments, axis=-1).mean()) if len(soft_assignments) else 0.0,
            "mean_top1_margin": mean_top1_margin_from_assignments(soft_assignments),
            "effective_support_size": effective_support_size_from_assignments(soft_assignments),
            "soft_usage_entropy": normalized_entropy(soft_usage_probs),
            "soft_mean_offdiag_code_similarity": float(soft_offdiag.mean()) if len(soft_offdiag) else 0.0,
        }
        if token_posteriors is not None and token_mask is not None:
            native_soft_metrics["within_chunk_token_agreement"] = within_chunk_token_agreement(
                np.asarray(token_posteriors, dtype=np.float32),
                np.asarray(token_mask, dtype=np.float32),
            )

    return {
        "metrics": metrics,
        "native_soft_metrics": native_soft_metrics,
        "analysis_protocol": {
            "analysis_view": analysis_view,
            "analysis_projection": analysis_projection,
        },
        "usage_counts": usage_counts.tolist(),
        "usage_probabilities": usage_probs.tolist(),
        "vocabulary": vocabulary,
        "instruction_labels": instruction_labels,
        "word_matrix": word_matrix,
        "instruction_matrix": instruction_matrix,
        "code_similarity_matrix": code_similarity_matrix,
        "per_code_instruction_heatmaps": per_code_instruction_heatmaps,
        "per_code_summary": per_code_summary,
    }


def build_quality_summary(
    reconstruction_metrics: dict,
    semantic_metrics: dict,
    num_codes: int,
) -> dict:
    flags = []
    notes = []

    active_code_ratio = float(semantic_metrics.get("active_code_ratio", 0.0))
    max_usage_probability = float(semantic_metrics.get("max_usage_probability", 1.0))
    instruction_purity = float(semantic_metrics.get("instruction_purity", 0.0))
    instruction_nmi = float(semantic_metrics.get("instruction_nmi", 0.0))
    mean_instruction_entropy = float(semantic_metrics.get("mean_instruction_entropy", 1.0))
    mean_top_instruction_probability = float(semantic_metrics.get("mean_top_instruction_probability", 0.0))
    mean_offdiag_similarity = float(semantic_metrics.get("mean_offdiag_code_similarity", 1.0))

    if active_code_ratio <= 0.2 or max_usage_probability >= 0.8:
        flags.append("collapsed_usage")
        notes.append(
            f"Only about {active_code_ratio * num_codes:.1f}/{num_codes} codes are active "
            f"and the dominant code takes {max_usage_probability:.2%} of assignments."
        )
    elif active_code_ratio <= 0.5 or max_usage_probability >= 0.45:
        flags.append("imbalanced_usage")
        notes.append("Code usage is imbalanced; several codes are still under-utilized.")

    if instruction_purity < 0.2 and instruction_nmi < 0.1:
        flags.append("weak_instruction_alignment")
        notes.append("Instruction labels and code assignments are only weakly correlated.")

    if mean_instruction_entropy > 0.8 or mean_top_instruction_probability < 0.22:
        flags.append("mixed_code_semantics")
        notes.append("Each code is still covering too many different instructions.")

    if mean_offdiag_similarity > 0.85:
        flags.append("overlapping_codes")
        notes.append("Different codes still have very similar instruction distributions.")

    if "collapsed_usage" in flags:
        status = "collapsed"
    elif flags:
        status = "needs_work"
    else:
        status = "usable"

    return {
        "status": status,
        "flags": flags,
        "notes": notes,
        "reconstruction_loss": float(reconstruction_metrics.get("recon_loss", 0.0)),
        "guidance": [
            "Track test recon_loss together with instruction_purity and instruction_nmi, not recon_loss alone.",
            "Prefer checkpoints with lower mean_instruction_entropy and lower mean_offdiag_code_similarity when reconstruction is comparable.",
            "Inspect raw and discriminative wordclouds together: raw shows frequency, discriminative highlights code-specific semantics.",
        ],
    }


def build_softvq_summary(
    reconstruction_metrics: dict,
    semantic_metrics: dict,
    native_soft_metrics: dict,
) -> dict:
    if not native_soft_metrics:
        return {}

    mean_posterior_entropy = float(native_soft_metrics.get("mean_posterior_entropy", 1.0))
    mean_top1_probability = float(native_soft_metrics.get("mean_top1_probability", 0.0))
    mean_top1_margin = float(native_soft_metrics.get("mean_top1_margin", 0.0))
    effective_support = float(native_soft_metrics.get("effective_support_size", 0.0))
    soft_usage_entropy = float(native_soft_metrics.get("soft_usage_entropy", 1.0))
    hard_soft_agreement = float(native_soft_metrics.get("hard_soft_agreement", 0.0))
    active_codes = int(reconstruction_metrics.get("active_codes", 0))
    instruction_nmi = float(semantic_metrics.get("instruction_nmi", 0.0))
    instruction_purity = float(semantic_metrics.get("instruction_purity", 0.0))

    flags = []
    notes = []

    if mean_posterior_entropy > 0.95:
        flags.append("flat_posterior")
        notes.append("Posterior entropy is still very high; assignments remain close to uniform.")
    if mean_top1_probability < 0.1:
        flags.append("weak_top1")
        notes.append("Top-1 posterior probability is still weak and does not indicate a stable dominant code.")
    if mean_top1_margin < 0.01:
        flags.append("small_top1_margin")
        notes.append("Top-1 and Top-2 posterior scores are still too close.")
    if effective_support > 12:
        flags.append("wide_support")
        notes.append("Each sample is still using too many codes in expectation.")
    if soft_usage_entropy < 0.4:
        flags.append("soft_usage_collapse")
        notes.append("Soft usage entropy is collapsing; the posterior is becoming too concentrated globally.")
    if active_codes <= 1:
        flags.append("projected_hard_collapse")
        notes.append("Projected hard view is still effectively collapsed to a single code.")
    if hard_soft_agreement < 0.75:
        flags.append("weak_hard_soft_alignment")
        notes.append("Soft latent and projected hard code are not aligned enough yet.")

    phase_c_ready = (
        mean_top1_probability >= 0.20
        and effective_support <= 8.0
        and active_codes >= 6
    )

    if phase_c_ready and instruction_nmi > 0.0 and hard_soft_agreement >= 0.75:
        status = "ready_for_token_retry"
    elif "soft_usage_collapse" in flags:
        status = "stop_candidate"
    elif flags:
        status = "needs_more_sharpening"
    else:
        status = "promising"

    return {
        "status": status,
        "flags": flags,
        "notes": notes,
        "phase_c_gate": {
            "mean_top1_probability_ge_0_20": bool(mean_top1_probability >= 0.20),
            "effective_support_size_le_8": bool(effective_support <= 8.0),
            "active_codes_ge_6": bool(active_codes >= 6),
            "instruction_nmi_positive": bool(instruction_nmi > 0.0),
            "hard_soft_agreement_ge_0_75": bool(hard_soft_agreement >= 0.75),
        },
        "key_values": {
            "mean_posterior_entropy": mean_posterior_entropy,
            "mean_top1_probability": mean_top1_probability,
            "mean_top1_margin": mean_top1_margin,
            "effective_support_size": effective_support,
            "soft_usage_entropy": soft_usage_entropy,
            "hard_soft_agreement": hard_soft_agreement,
            "active_codes": active_codes,
            "instruction_nmi": instruction_nmi,
            "instruction_purity": instruction_purity,
        },
    }


def build_purity_diagnosis(semantic_metrics: dict) -> dict:
    likely_causes = []
    recommended_experiments = []

    instruction_nmi = float(semantic_metrics.get("instruction_nmi", 0.0))
    instruction_purity = float(semantic_metrics.get("instruction_purity", 0.0))
    mean_instruction_entropy = float(semantic_metrics.get("mean_instruction_entropy", 1.0))
    mean_top_instruction_probability = float(semantic_metrics.get("mean_top_instruction_probability", 0.0))
    mean_offdiag_similarity = float(semantic_metrics.get("mean_offdiag_code_similarity", 1.0))
    active_code_ratio = float(semantic_metrics.get("active_code_ratio", 0.0))
    max_usage_probability = float(semantic_metrics.get("max_usage_probability", 1.0))

    if instruction_nmi < 0.2 or instruction_purity < 0.2:
        likely_causes.append("instruction signal is weaker than the reconstruction objective")
        recommended_experiments.append(
            "add an explicit instruction supervision loss on code embeddings, e.g. contrastive code-instruction alignment or instruction classification on quantized codes"
        )

    if mean_offdiag_similarity > 0.85:
        likely_causes.append("different codes are encoding very similar instruction distributions")
        recommended_experiments.append(
            "add code separation regularization, e.g. orthogonality / cosine margin between code embeddings or a diversity penalty between per-code instruction prototypes"
        )

    if mean_instruction_entropy > 0.8 or mean_top_instruction_probability < 0.22:
        likely_causes.append("each code is still semantically mixed instead of specializing")
        recommended_experiments.append(
            "reduce the codebook size or increase horizon so that each code is forced to represent a broader but cleaner semantic unit"
        )

    if active_code_ratio < 0.8 or max_usage_probability > 0.3:
        likely_causes.append("usage imbalance is making some codes dominate semantic allocation")
        recommended_experiments.append(
            "increase usage balancing pressure, e.g. entropy regularization over code assignments or batch-level code usage balancing"
        )

    if not likely_causes:
        likely_causes.append("the main remaining issue is fine-grained semantic overlap rather than collapse")
        recommended_experiments.append(
            "keep the current reconstruction setup and add a light language-aware regularizer before making larger architecture changes"
        )

    return {
        "likely_causes": likely_causes,
        "recommended_experiments": recommended_experiments,
    }


def save_semantic_artifacts(
    summary: dict,
    output_dir: str | Path,
    max_words_in_cloud: int,
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_wordcloud_dir = output_dir / "wordclouds_raw"
    discriminative_wordcloud_dir = output_dir / "wordclouds_discriminative"
    usage_heatmap_dir = output_dir / "usage_heatmaps"

    for stale_dir in (
        raw_wordcloud_dir,
        discriminative_wordcloud_dir,
        usage_heatmap_dir,
        output_dir / "wordclouds",
    ):
        if stale_dir.exists():
            shutil.rmtree(stale_dir)

    for stale_file in (
        output_dir / "code_usage_bar.png",
        output_dir / "code_word_usage_heatmap.png",
        output_dir / "code_instruction_usage_heatmap.png",
        output_dir / "code_similarity_heatmap.png",
        output_dir / "code_position_heatmap.png",
        output_dir / "analysis_report.json",
    ):
        if stale_file.exists():
            stale_file.unlink()

    raw_wordcloud_dir.mkdir(parents=True, exist_ok=True)
    discriminative_wordcloud_dir.mkdir(parents=True, exist_ok=True)
    usage_heatmap_dir.mkdir(parents=True, exist_ok=True)

    usage_probs = np.asarray(summary["usage_probabilities"], dtype=np.float32)
    num_codes = len(usage_probs)

    save_usage_bar(usage_probs, output_dir / "code_usage_bar.png")

    save_heatmap(
        np.asarray(summary["word_matrix"], dtype=np.float32),
        [f"code_{idx:02d}" for idx in range(num_codes)],
        summary["vocabulary"],
        "Code-Word Usage Heatmap",
        output_dir / "code_word_usage_heatmap.png",
    )

    save_heatmap(
        np.asarray(summary["instruction_matrix"], dtype=np.float32),
        [f"code_{idx:02d}" for idx in range(num_codes)],
        summary["instruction_labels"],
        "Code-Instruction Usage Heatmap",
        output_dir / "code_instruction_usage_heatmap.png",
        cmap="Blues",
    )

    save_heatmap(
        np.asarray(summary["code_similarity_matrix"], dtype=np.float32),
        [f"code_{idx:02d}" for idx in range(num_codes)],
        [f"code_{idx:02d}" for idx in range(num_codes)],
        "Code Semantic Similarity Heatmap",
        output_dir / "code_similarity_heatmap.png",
        cmap="mako",
    )

    per_code_files = {}
    for code in range(num_codes):
        code_key = f"code_{code:02d}"
        raw_counter = Counter(
            {
                item["item"]: int(item["count"])
                for item in summary["per_code_summary"][code_key]["top_words"]
            }
        )
        discriminative_counter = Counter(
            {
                item["item"]: float(item["score"])
                for item in summary["per_code_summary"][code_key]["top_exclusive_words"]
            }
        )

        raw_wordcloud_path = raw_wordcloud_dir / f"{code_key}.png"
        draw_wordcloud(
            weights=dict(raw_counter),
            path=raw_wordcloud_path,
            title=f"{code_key} - raw_instruction",
            max_words=max_words_in_cloud,
            seed=code,
        )

        discriminative_wordcloud_path = discriminative_wordcloud_dir / f"{code_key}.png"
        draw_wordcloud(
            weights=dict(discriminative_counter),
            path=discriminative_wordcloud_path,
            title=f"{code_key} - discriminative_instruction",
            max_words=max_words_in_cloud,
            seed=100 + code,
        )

        heatmap_info = summary["per_code_instruction_heatmaps"][code_key]
        usage_heatmap_path = usage_heatmap_dir / f"{code_key}.png"
        save_heatmap(
            np.asarray(heatmap_info["matrix"], dtype=np.float32),
            heatmap_info["row_labels"],
            heatmap_info["col_labels"],
            f"{code_key} Instruction Usage Heatmap",
            usage_heatmap_path,
            cmap="rocket_r",
        )
        per_code_files[code_key] = {
            "raw_wordcloud": str(raw_wordcloud_path.resolve()),
            "discriminative_wordcloud": str(discriminative_wordcloud_path.resolve()),
            "usage_heatmap": str(usage_heatmap_path.resolve()),
        }

    return {
        "analysis_dir": str(output_dir.resolve()),
        "raw_wordcloud_dir": str(raw_wordcloud_dir.resolve()),
        "discriminative_wordcloud_dir": str(discriminative_wordcloud_dir.resolve()),
        "usage_heatmap_dir": str(usage_heatmap_dir.resolve()),
        "files": {
            "code_usage_bar": str((output_dir / "code_usage_bar.png").resolve()),
            "code_word_usage_heatmap": str((output_dir / "code_word_usage_heatmap.png").resolve()),
            "code_instruction_usage_heatmap": str((output_dir / "code_instruction_usage_heatmap.png").resolve()),
            "code_similarity_heatmap": str((output_dir / "code_similarity_heatmap.png").resolve()),
        },
        "per_code_files": per_code_files,
    }
