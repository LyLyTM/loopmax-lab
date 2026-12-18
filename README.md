# loopmax-lab

Mô phỏng cơ chế **LoopMax — Aggressive Speculative Decoding for Looped
Transformers** ([arXiv:2612.11533](https://arxiv.org/abs/2612.11533),
nộp 07/12/2026): looped Transformer tái dùng một stack block qua L vòng
recurrent nên decode chậm hơn model thường cùng cỡ tham số. LoopMax
tái dùng trọng số của chính target và prefix KV của vòng lặp cuối để
draft nhiều token song song ở độ sâu nông, rồi verify ở độ sâu đầy đủ;
một lượt verify có thể kiểm nhiều block draft nối tiếp (speculative
verification across recurrent depths). Bài báo: decode nhanh trung
bình 9,9× so AR, 1,9× speedup của DFlash, 2,8× của LoopSpec, acceptance
length trung bình trên 16 token (2,8× DFlash, 3,5× LoopSpec).

Repo đo các trục quyết định cơ chế có đáng hay không — chất lượng draft
bão hoà nhanh cỡ nào theo độ sâu, cỡ block, multi-block có thật sự trả
được chi phí draft thêm không, ngữ cảnh dài, và đảo ngược số liệu bài
báo — bằng mô hình tổng hợp: L=8 vòng, alpha(d) = 0,98 − 0,30·e^(−d/1,2),
draft song song trong block suy giảm alpha theo vị trí (hệ số 0,995^i,
reset giữa các block vì block sau điều kiện hoá trên block trước), chi
phí draft d lượt qua stack cho mỗi block, verify L lượt cho mọi token
đề xuất, token AR tốn L đơn vị. Python thuần, không phụ thuộc.

## Kết quả chính (benchmark 10 bảng, ~0,1 giây)

Mặc định: L=8, d=3, B=16, K=1.

- **Draft nông thắng draft sâu và draft model riêng**: mặc định
  alpha(3)=0,955, acceptance 9,45, speedup **6,08×** (Monte Carlo khớp
  giải tích 10,42 vs 10,45 token/vòng); tối ưu lưới d=4/B=24/K=1 cho
  6,33×; draft model riêng kiểu DFlash (alpha=0,83, B=8) chỉ 2,48×.
  Độ sâu tối ưu nằm trong khoảng d=3–4 của L=8 — draft ở độ sâu đầy đủ
  (d=8) acceptance cao nhất 11,28 nhưng speedup chỉ 4,91×.
- **Toàn bộ cơ chế đặt cược vào chất lượng bão hoà sớm**: tau (tốc độ
  bão hoà alpha theo độ sâu) 0,5 → tối ưu d=2, speedup 7,94×; tau=1,2
  → 6,33×; tau=3 → phải draft d=8 (hết nông), 4,37×; tau=6 → 3,02×.
  Nếu vòng recurrent sau vẫn đóng góp chất lượng đều, không có "độ sâu
  nông miễn phí" để khai thác.
- **Block có điểm ngọt B≈24**: B=8 acceptance 6,25/speedup 4,69×,
  B=16 9,45/6,08×, B=24 10,66/6,16×, B=64 acceptance bão hoà 11,06
  nhưng speedup sụp 4,39× — token đề xuất thừa mua acceptance rẻ hơn
  chi phí verify chúng.
- **Multi-block tăng acceptance nhưng thường không trả được chi phí**:
  cùng 32 token, chia 1×32 → 2×16 → 4×8 → 8×4 acceptance tăng
  10,98 → 11,95 → 13,67 → 15,07 (reset suy giảm vị trí có thật) nhưng
  speedup giảm 5,81 → 5,31 → 4,60 → 3,43× vì mỗi block thêm một lượt
  draft. K=2 chỉ thắng K=1 khi alpha0 ≳ 0,985 (ở alpha0=0,99:
  7,75 vs 7,67×; alpha0=0,97 vẫn thua 6,17 vs 6,69×). Multi-block là
  cược vào alpha cực cao — đúng chế độ bài báo công bố (acceptance
  >16), không phải mặc định an toàn.
- **Song song thắng tuần tự kể cả khi suy giảm vị trí mạnh**: mỗi kiểu
  ở cấu hình tốt nhất của nó, decay 1,0 → song song 9,34× vs tuần tự
  2,45×; decay 0,98 → 4,49 vs 2,45×; decay 0,95 → 3,52 vs 2,45×.
  Draft tuần tự bằng chính trọng số target quá đắt (mỗi token một lượt
  qua d vòng), nên song song là điều kiện tiên quyết chứ không phải
  tối ưu phụ.
- **Thích ứng theo độ khó đoạn đáng giá nếu tín hiệu đủ tốt**: workload
  trộn 30% đoạn khó (alpha −0,25), cấu hình cố định 4,83×; oracle chọn
  cấu hình theo loại đoạn 5,37× (+11%); tín hiệu đúng 80% còn 5,03×,
  đúng 60% thì 4,67× — tệ hơn cố định. Ngưỡng hoà vốn quanh 70% độ
  chính xác tín hiệu.
- **Ngữ cảnh dài thu hẹp block tối ưu**: chi phí attention của verify
  tăng theo ngữ cảnh×token đề xuất; ở ctx=262K, B=8 (2,31×) thắng
  B=16 (1,99×) và K=2 sụp 1,33×. KV giữ mọi vòng tốn gấp L lần chỉ
  vòng cuối (ctx=131K, 8 KiB/token/vòng: 8,00 vs 1,00 GiB) — tái dùng
  prefix KV vòng cuối là tiết kiệm bộ nhớ bậc nhất nếu verify không
  cần KV từng vòng của phần prefix.
- **Đảo ngược số liệu bài báo**: acceptance 16 với B=16 là trần tuyệt
  đối (alpha=1,000) nên block hiệu dụng phải >16; B=32 hàm ý
  alpha≈0,953. DFlash acceptance 5,71 hàm ý alpha≈0,863, LoopSpec 4,57
  hàm ý 0,828. Speedup 9,9× với ~17 token/vòng hàm ý mỗi vòng tốn
  1,72 token AR — đắt hơn vòng DFlash hàm ý (1,29) và LoopSpec (1,58):
  LoopMax thắng bằng acceptance, không phải bằng vòng rẻ.

## Chạy

```bash
python3 -m unittest discover -s tests   # 24 test
python3 benchmarks/bench_loopmax.py     # 10 bảng
```

## English summary

Synthetic simulation of LoopMax (arXiv:2612.11533): shallow-depth
parallel drafting for looped Transformers reusing target weights and
final-loop prefix KV, with multi-block speculative verification.
Findings: optimal draft depth is interior (d=3–4 of L=8, ~6.1–6.3x in
the model vs 2.5x for a separate small drafter); the whole scheme bets
on draft quality saturating early in recurrent depth (tau 0.5→6 drops
optimal speedup 7.9x→3.0x and pushes optimal depth to full); block size
peaks near 24; multi-block proposals raise acceptance (10.98→15.07 for
32 tokens split 8x4) but only pay off at alpha0 ≳ 0.985; parallel
drafting beats autoregressive drafting even under strong position
decay; difficulty-adaptive configs help only above ~70% signal
accuracy; long context shrinks the optimal block; inverting the
paper's numbers implies alpha≈0.95 at block 32 and a per-round cost of
1.72 AR tokens — it wins on acceptance, not on cheap rounds.
