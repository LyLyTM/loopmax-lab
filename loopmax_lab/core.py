"""Mô hình tổng hợp cơ chế LoopMax (arXiv:2612.11533).

LoopMax: looped Transformer (một stack block dùng chung, lặp L vòng
recurrent) draft nhiều token song song ở độ sâu nông d < L, tái dùng
trọng số của chính target và prefix KV của vòng lặp cuối; verify ở độ
sâu đầy đủ, và một lượt verify có thể kiểm nhiều block draft nối tiếp
(speculative verification across recurrent depths).

Mô hình ở đây cố ý tối giản để đo các trục quyết định cơ chế:
- alpha(d): xác suất một token draft được accept theo độ sâu draft,
  bão hoà mũ theo d (chất lượng tăng nhanh ở vòng đầu rồi phẳng).
- Draft song song trong một block: token ở vị trí i không nhìn thấy
  token draft trước nó nên alpha suy giảm theo vị trí (hệ số r^i);
  sang block mới, draft được điều kiện hoá trên block trước (chưa
  verify) nên suy giảm reset — đây là giá trị của multi-block.
- Chi phí: một lượt AR = L đơn vị (L vòng). Draft song song một block
  tốn d lượt qua stack cho cả block (cộng phần tính toán tăng chậm
  theo số vị trí); verify tốn L lượt cho mọi token đề xuất.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    loops: int = 8            # L: số vòng recurrent của target
    depth: int = 3            # d: độ sâu draft (vòng)
    block: int = 16           # B: token mỗi block draft song song
    blocks: int = 1           # K: số block cho một lượt verify
    alpha_max: float = 0.98   # alpha khi draft ở độ sâu đầy đủ
    amp: float = 0.30         # biên độ thiếu hụt alpha ở d=0
    tau: float = 1.2          # tốc độ bão hoà chất lượng theo độ sâu
    decay: float = 0.995      # suy giảm alpha theo vị trí trong block
    width_cost: float = 1.0 / 64.0  # chi phí biên mỗi vị trí song song


def alpha_depth(depth: float, alpha_max: float = 0.98, amp: float = 0.30,
                tau: float = 1.2) -> float:
    """Alpha của token đầu block khi draft ở độ sâu `depth` vòng."""
    if depth < 0 or tau <= 0:
        raise ValueError("depth >= 0 và tau > 0")
    return max(0.0, min(1.0, alpha_max - amp * math.exp(-depth / tau)))


def position_alphas(cfg: Config, alpha0: float | None = None) -> list[float]:
    """Alpha từng vị trí đề xuất: suy giảm trong block, reset giữa block."""
    if alpha0 is None:
        alpha0 = alpha_depth(cfg.depth, cfg.alpha_max, cfg.amp, cfg.tau)
    out: list[float] = []
    for _ in range(cfg.blocks):
        for i in range(cfg.block):
            out.append(max(0.0, min(1.0, alpha0 * cfg.decay ** i)))
    return out


def expected_tokens(alphas: list[float]) -> float:
    """Kỳ vọng token thu được mỗi vòng (accepted + 1 token bonus/resample).

    E = sum_{i=0}^{n} prod_{j<i} alpha_j.
    """
    total, surv = 0.0, 1.0
    for a in alphas:
        total += surv
        surv *= a
    return total + surv


def expected_accepted(alphas: list[float]) -> float:
    return expected_tokens(alphas) - 1.0


def draft_cost(cfg: Config, mode: str = "parallel") -> float:
    """Chi phí draft theo đơn vị một vòng stack trên một vị trí.

    parallel: mỗi block một lượt qua d vòng, chi phí vị trí tăng chậm.
    ar: draft tuần tự từng token, B*K lượt qua d vòng.
    """
    n = cfg.block * cfg.blocks
    if mode == "parallel":
        return cfg.blocks * cfg.depth * (1.0 + cfg.width_cost * cfg.block)
    if mode == "ar":
        return n * cfg.depth
    raise ValueError(mode)


def verify_cost(cfg: Config, context: int = 0,
                attn_per_token: float = 0.0) -> float:
    """Verify độ sâu đầy đủ: L vòng trên mọi token đề xuất.

    attn_per_token: chi phí attention biên mỗi token ngữ cảnh, tính
    theo mỗi token đề xuất (ngữ cảnh dài làm verify đắt dần).
    """
    n = cfg.block * cfg.blocks
    return cfg.loops * (1.0 + cfg.width_cost * n) + attn_per_token * context * n


def round_cost(cfg: Config, mode: str = "parallel", context: int = 0,
               attn_per_token: float = 0.0) -> float:
    return draft_cost(cfg, mode) + verify_cost(cfg, context, attn_per_token)


def speedup(cfg: Config, mode: str = "parallel", alpha0: float | None = None,
            context: int = 0, attn_per_token: float = 0.0) -> float:
    """So với decode AR thuần (mỗi token tốn L đơn vị)."""
    if mode == "ar":
        alphas = [alpha_depth(cfg.depth, cfg.alpha_max, cfg.amp, cfg.tau)] * (
            cfg.block * cfg.blocks)
    else:
        alphas = position_alphas(cfg, alpha0)
    ar_token_cost = cfg.loops + attn_per_token * context
    return expected_tokens(alphas) * ar_token_cost / round_cost(
        cfg, mode, context, attn_per_token)


def separate_draft_speedup(loops: int = 8, alpha: float = 0.83, block: int = 8,
                           draft_unit_cost: float = 0.8,
                           width_cost: float = 1.0 / 64.0) -> float:
    """Baseline draft model riêng nhỏ (kiểu DFlash): alpha cố định thấp hơn,
    draft tuần tự rẻ, verify độ sâu đầy đủ."""
    toks = expected_tokens([alpha] * block)
    cost = block * draft_unit_cost + loops * (1.0 + width_cost * block)
    return toks * loops / cost


def simulate_rounds(alphas: list[float], rounds: int = 4000,
                    seed: int = 0) -> float:
    """Monte Carlo token/vòng để đối chiếu công thức kỳ vọng."""
    rng = random.Random(seed)
    total = 0
    for _ in range(rounds):
        got = 1  # token bonus/resample luôn có
        for a in alphas:
            if rng.random() < a:
                got += 1
            else:
                break
        total += got
    return total / rounds


def best_config(base: Config, depths=range(1, 9), blocks_list=(4, 8, 12, 16, 24, 32),
                ks=(1, 2, 3, 4)) -> tuple[Config, float]:
    best, best_sp = base, -1.0
    for d in depths:
        for b in blocks_list:
            for k in ks:
                cfg = Config(**{**base.__dict__, "depth": d, "block": b,
                                "blocks": k})
                sp = speedup(cfg)
                if sp > best_sp:
                    best, best_sp = cfg, sp
    return best, best_sp


def mixture_speedup(cfg: Config, hard_frac: float = 0.3,
                    hard_drop: float = 0.25) -> float:
    """Workload trộn token dễ/khó: alpha0 giảm ở đoạn khó.

    Tốc độ tổng hợp tính theo tổng token / tổng chi phí (chi phí mỗi
    vòng như nhau), không phải trung bình của speedup từng đoạn.
    """
    a_easy = alpha_depth(cfg.depth, cfg.alpha_max, cfg.amp, cfg.tau)
    toks = ((1 - hard_frac) * expected_tokens(position_alphas(cfg, a_easy))
            + hard_frac * expected_tokens(
                position_alphas(cfg, max(0.0, a_easy - hard_drop))))
    return toks * cfg.loops / round_cost(cfg)


def adaptive_speedup(cfg: Config, hard_frac: float = 0.3,
                     hard_drop: float = 0.25, signal_acc: float = 1.0) -> float:
    """Chọn cấu hình (depth/block/blocks) theo độ khó dự đoán của đoạn.

    Với mỗi loại đoạn tin tưởng, chọn cấu hình tối ưu token/chi phí
    trong lưới ứng viên; signal_acc=1 là oracle biết đúng loại đoạn,
    <1 chọn nhầm cấu hình của loại kia với xác suất 1-signal_acc.
    """
    candidates = [Config(**{**cfg.__dict__, "depth": d, "block": b,
                             "blocks": k})
                  for d in range(1, 7) for b in (8, 16, 24) for k in (1, 2)]

    def pick(drop: float) -> Config:
        return max(candidates, key=lambda c: expected_tokens(position_alphas(
            c, max(0.0, alpha_depth(c.depth, c.alpha_max, c.amp, c.tau)
                   - drop))) / round_cost(c))

    chosen = {0.0: pick(0.0), hard_drop: pick(hard_drop)}
    cases = [((1 - hard_frac) * signal_acc, chosen[0.0], 0.0),
             ((1 - hard_frac) * (1 - signal_acc), chosen[hard_drop], 0.0),
             (hard_frac * signal_acc, chosen[hard_drop], hard_drop),
             (hard_frac * (1 - signal_acc), chosen[0.0], hard_drop)]
    toks = sum(w * expected_tokens(position_alphas(
        c, max(0.0, alpha_depth(c.depth, c.alpha_max, c.amp, c.tau) - drop)))
        for w, c, drop in cases)
    cost = sum(w * round_cost(c) for w, c, _ in cases)
    return toks * cfg.loops / cost


def kv_bytes(context: int, loops: int, bytes_per_token_loop: int = 8192,
             store_all_loops: bool = True) -> int:
    """KV phải giữ: mọi vòng recurrent, hoặc chỉ vòng cuối (LoopMax tái
    dùng prefix KV vòng cuối để draft)."""
    return context * bytes_per_token_loop * (loops if store_all_loops else 1)


def invert_alpha(acceptance_length: float, block: int) -> float | None:
    """Alpha hằng số hàm ý bởi acceptance length cho trước (block token).

    Trả None nếu acceptance length vượt trần block (không khả thi).
    """
    if acceptance_length > block:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if expected_accepted([mid] * block) < acceptance_length:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def invert_round_cost(speedup_value: float, tokens_per_round: float) -> float:
    """Chi phí một vòng hàm ý, theo đơn vị một token AR."""
    return tokens_per_round / speedup_value
