# Ghi chú mô hình loopmax-lab

## Nguồn
- LoopMax: Aggressive Speculative Decoding for Looped Transformers,
  arXiv:2612.11533, nộp 07/12/2026. Abstract đối chiếu trực tiếp
  19/12/2026: tái dùng trọng số target + prefix KV vòng lặp cuối, draft
  nhiều token song song ở độ sâu nông, speculative verification across
  recurrent depths (nhiều block cho một lượt verify độ sâu đầy đủ);
  decode trung bình 9,9×, 1,9× speedup DFlash, 2,8× LoopSpec,
  acceptance length trung bình >16 (2,8× DFlash, 3,5× LoopSpec).

## Giả định mô hình (và chỗ nó có thể sai)
- alpha(d) bão hoà mũ theo độ sâu draft, hiệu chuẩn alpha_max=0,98,
  amp=0,30, tau=1,2 để acceptance mặc định ~9,5 và tối ưu d nông.
  Quan hệ thật phụ thuộc cách huấn luyện looped model (early-exit
  supervision hay không); bảng 3 quét tau chính vì đây là giả định
  quyết định nhất.
- Draft song song suy giảm alpha theo vị trí nhân tính 0,995^i và reset
  hoàn toàn giữa block. Thật ra block sau điều kiện hoá trên draft chưa
  verify nên lỗi block trước lan sang — reset một phần, lợi ích chia
  đoạn thật nhỏ hơn mô hình (mà mô hình đã cho multi-block thua ở
  alpha thường).
- Chi phí một lượt qua stack gần như không đổi theo số vị trí song song
  (cộng 1/64 mỗi vị trí). Đúng khi weight-read bound (batch nhỏ); batch
  lớn/compute bound làm draft block và verify đắt hơn, speedup thấp hơn.
- Verify một lượt cho mọi token đề xuất, không tính tree attention,
  mask, hay verify từng phần theo độ sâu trung gian (bài báo có thể
  prune sớm ở độ sâu giữa — nếu vậy multi-block rẻ hơn mô hình này).
- Acceptance độc lập giữa các vị trí cho trước alpha từng vị trí;
  workload trộn dễ/khó chỉ hai mức. Entropy thật biến thiên liên tục và
  tương quan theo đoạn dài hơn một vòng.
- KV: bảng 9 chỉ tính dung lượng giữ, không khẳng định verify bỏ được
  KV từng vòng của prefix; đó là câu hỏi kiến trúc của bài báo gốc.
- Đảo ngược số liệu giả định acceptance length = token draft được accept
  trung bình (không gồm bonus) và speedup đo trên cùng baseline AR;
  định nghĩa khác (gồm bonus, batch khác) dịch các con số hàm ý.
