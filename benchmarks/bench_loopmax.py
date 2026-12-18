"""Benchmark 10 bảng cho loopmax-lab. Chạy: python3 benchmarks/bench_loopmax.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loopmax_lab.core import (
    Config, adaptive_speedup, alpha_depth, best_config, expected_accepted,
    expected_tokens, invert_alpha, invert_round_cost, kv_bytes,
    mixture_speedup, position_alphas, round_cost, separate_draft_speedup,
    simulate_rounds, speedup,
)


def table(title):
    print(f"\n== {title} ==")


def main():
    cfg = Config()
    table("1. Mặc định vs baseline (L=8, d=3, B=16, K=1)")
    print(f"alpha(d=3)={alpha_depth(3):.3f} acceptance="
          f"{expected_accepted(position_alphas(cfg)):.2f} speedup={speedup(cfg):.2f}x")
    print(f"Monte Carlo token/vòng={simulate_rounds(position_alphas(cfg), 20000):.2f}"
          f" vs giải tích {expected_tokens(position_alphas(cfg)):.2f}")
    print(f"draft model riêng (alpha=0,83, B=8): {separate_draft_speedup():.2f}x")
    bc, sp = best_config(cfg)
    print(f"tối ưu lưới: d={bc.depth} B={bc.block} K={bc.blocks} -> {sp:.2f}x")

    table("2. Độ sâu draft d (B=16, K=1)")
    for d in range(1, 9):
        c = Config(depth=d)
        print(f"d={d} alpha={alpha_depth(d):.3f} acc="
              f"{expected_accepted(position_alphas(c)):.2f} speedup={speedup(c):.2f}x")

    table("3. Tốc độ bão hoà chất lượng tau -> cấu hình tối ưu")
    for tau in (0.5, 1.0, 1.2, 3.0, 6.0):
        bc, sp = best_config(Config(tau=tau))
        print(f"tau={tau}: d={bc.depth} B={bc.block} K={bc.blocks} speedup={sp:.2f}x")

    table("4. Cỡ block B (d=3, K=1)")
    for b in (4, 8, 12, 16, 24, 32, 48, 64):
        c = Config(block=b)
        print(f"B={b} acc={expected_accepted(position_alphas(c)):.2f} "
              f"speedup={speedup(c):.2f}x")

    table("5. Multi-block: cùng tổng 32 token, chia đoạn khác nhau (d=3)")
    for desc, b, k in [("1x32", 32, 1), ("2x16", 16, 2), ("4x8", 8, 4),
                       ("8x4", 4, 8)]:
        c = Config(block=b, blocks=k)
        print(f"{desc}: acc={expected_accepted(position_alphas(c)):.2f} "
              f"speedup={speedup(c):.2f}x")
    print("-- K theo alpha0 (d=3, B=16): multi-block chỉ đáng khi alpha rất cao")
    for a0 in (0.85, 0.90, 0.95, 0.97, 0.99):
        row = [expected_tokens(position_alphas(Config(blocks=k), a0)) * 8
               / round_cost(Config(blocks=k)) for k in (1, 2, 3)]
        print(f"alpha0={a0}: K=1 {row[0]:.2f}x  K=2 {row[1]:.2f}x  K=3 {row[2]:.2f}x")

    table("6. Draft song song vs tuần tự (mỗi kiểu ở cấu hình tốt nhất của nó)")
    for r in (1.0, 0.995, 0.99, 0.98, 0.95):
        par = max(speedup(Config(depth=d, block=b, decay=r))
                  for d in range(1, 7) for b in (8, 16, 24, 32))
        ar = max(speedup(Config(depth=d, block=b, decay=r), mode="ar")
                 for d in range(1, 7) for b in (4, 6, 8, 12, 16))
        print(f"decay={r}: song song {par:.2f}x  tuần tự {ar:.2f}x")

    table("7. Workload trộn dễ/khó + chọn cấu hình thích ứng")
    print(f"cố định: {mixture_speedup(cfg):.2f}x")
    for s in (1.0, 0.9, 0.8, 0.6, 0.5):
        print(f"thích ứng signal_acc={s}: {adaptive_speedup(cfg, signal_acc=s):.2f}x")

    table("8. Ngữ cảnh dài: chi phí attention của verify (attn=1e-5/token)")
    for ctx in (0, 4096, 16384, 65536, 262144):
        print(f"ctx={ctx}: B=8 {speedup(Config(block=8), context=ctx, attn_per_token=1e-5):.2f}x"
              f"  B=16 {speedup(cfg, context=ctx, attn_per_token=1e-5):.2f}x"
              f"  B=16 K=2 {speedup(Config(blocks=2), context=ctx, attn_per_token=1e-5):.2f}x")

    table("9. KV phải giữ: mọi vòng vs chỉ vòng cuối (8 KiB/token/vòng)")
    for ctx in (32768, 131072, 262144):
        print(f"ctx={ctx}: mọi vòng {kv_bytes(ctx, 8) / 2**30:.2f} GiB  "
              f"vòng cuối {kv_bytes(ctx, 8, store_all_loops=False) / 2**30:.2f} GiB")

    table("10. Đảo ngược số liệu bài báo (acceptance >16, speedup 9,9x)")
    print(f"alpha hàm ý acc=16: B=32 -> {invert_alpha(16, 32):.3f}; "
          f"B=16 -> {invert_alpha(16, 16):.3f} (trần, không khả thi thực tế)")
    print(f"DFlash acc={16/2.8:.2f} -> alpha={invert_alpha(16/2.8, 16):.3f}; "
          f"LoopSpec acc={16/3.5:.2f} -> alpha={invert_alpha(16/3.5, 16):.3f}")
    print(f"chi phí vòng hàm ý (đơn vị token AR): LoopMax "
          f"{invert_round_cost(9.9, 17):.2f}, DFlash "
          f"{invert_round_cost(9.9/1.9, 16/2.8+1):.2f}, LoopSpec "
          f"{invert_round_cost(9.9/2.8, 16/3.5+1):.2f}")


if __name__ == "__main__":
    main()
