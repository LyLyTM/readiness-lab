# readiness-lab

Mô hình hữu hạn **chính xác** (số hữu tỉ `Fraction`, thư viện chuẩn thuần)
của readiness bottleneck cho agent dài hạn, tự hình thức hoá từ abstract
của bài
[Bottleneck Certificates: Counterfactual Distillation for Readiness-Aware Long-Horizon LLM Agents](https://arxiv.org/abs/2612.38589)
(Yiyang Zhao, Qingxuan Le, mingxi Zou, Lizhen Qu, Zenglin Xu,
arXiv:2612.38589, nộp 23/12/2026).

> Chỉ đọc abstract. Benchmark agent, pipeline chưng cất và số liệu của bài
> báo **không** được tái lập ở đây. Mọi con số dưới đây là của mô hình nhỏ
> tự định nghĩa trong repo.

## Mô hình

- `n` nút tiên quyết có DAG: chỉ chuẩn bị được nút `i` khi các nút cha đã
  hoàn thành *và được xác minh* (trạng thái = tập con `S` đã xác minh).
  Chuẩn bị tốn chi phí `c_i` và một bước.
- Commit kết thúc episode: thành công với xác suất `p(S)`, thưởng `R`,
  thất bại phạt `F`. `p` phụ thuộc tuyến đường: mỗi tuyến `r` cần tập
  bottleneck `B_r`, mỗi bottleneck còn thiếu `i` nhân xác suất tuyến đó
  với hệ số `f_i ∈ (0, 1]` (`f_i = 1` là tiên quyết mồi nhử/decoy);
  `p(S) = max_r p_r · Π_{i ∈ B_r ∖ S} f_i`.
- Chân trời `H` bước; hết bước mà chưa commit nhận 0 (trừ chi phí đã bỏ).
- Chính sách tối ưu bằng DP chân trời hữu hạn trên `2^n` tập con, exact
  `Fraction`. Các chính sách hạn chế được đánh giá exact cùng động lực:
  commit ngay, chuẩn bị tất cả, myopic một bước (tín hiệu outcome cục bộ),
  chứng chỉ đếm (chỉ biết *số* nút đã xong), chứng chỉ bottleneck (biết
  *tên* các bottleneck còn thiếu của tuyến tốt nhất), chứng chỉ nhiễu
  (báo "sẵn sàng" sai với xác suất `eps`).
- Thêm: đo hiệu ứng bottleneck bằng đối chứng khớp (matched control) so
  ước lượng ngây thơ; tín hiệu giáo viên dạng lật bit chứng chỉ; chuyển
  giao sang cấu trúc readiness chưa thấy (đổi nhãn nút); giá trị của xác
  minh khi chuẩn bị không chắc chắn (thành công xác suất `q`, không quan
  sát được trừ khi trả chi phí verify).

## Phát hiện chính (benchmark 10 bảng, ~32 giây)

1. **Census 300 task** (n=6, H=8): tối ưu 0,6741; commit ngay 0,1096
   (tối ưu 36/300); chuẩn bị tất cả 0,5023 (17/300); myopic 0,3629
   (117/300); chứng chỉ đếm tốt nhất theo hindsight 0,6113 (112/300);
   **chứng chỉ bottleneck = tối ưu 300/300** ở thang chi phí gốc.
2. **Bẫy myopic**: chuỗi 4 bottleneck hệ số 1/2, `p=1/5`, chi phí 3/100 —
   chuẩn bị nút đầu tiên một mình lãi 1/80 < chi phí nên myopic commit
   ngay (0,0125), trong khi cả bó bốn nút đáng 2/25 = 0,08. Tín hiệu
   outcome cục bộ không thấy giá trị của *bó* tiên quyết.
3. **Commit sớm có thể là hợp lý**: H=1 tối ưu commit 135/200, bỏ cuộc
   65/200, không bao giờ chuẩn bị; H=8 chuẩn bị trước 181/200. Gap của
   chuẩn bị-tất-cả lớn nhất ở H=4 (0,3691), gap myopic tăng theo H rồi
   bão hoà (0,2865 từ H=8). Dạy "đừng commit sớm" mà không kèm chân trời
   là dạy sai ở deadline gần.
4. **Readiness không kèm kinh tế học thì hại**: nhân chi phí chuẩn bị
   ×8, gap của chứng chỉ bottleneck ("chuẩn bị hết bottleneck của tuyến
   tốt nhất") phình 0 → 0,6470, chuẩn bị-tất-cả gap 1,9745, trong khi
   myopic chỉ còn 0,0346. Tối ưu thường chuẩn bị một tập con nghiêm ngặt
   của bottleneck (25/150 ở thang gốc); ngưỡng một bottleneck là exact:
   chuẩn bị iff chi phí < lãi `R·p·(1−f)`.
5. **Chứng chỉ nhiễu**: báo sẵn-sàng sai `eps=0,05` đã cắt giá trị
   0,6753 → 0,5990; `eps=0,2` còn 0,4239; `eps=1` sụp về commit ngay
   0,1325. Độ tin cậy của chứng chỉ quan trọng hơn độ đầy đủ của nó.
6. **Nén chứng chỉ thành số đếm là thảm hoạ khi có decoy**: 3 decoy đứng
   trước 2 bottleneck, H=4 — tối ưu/chứng chỉ bottleneck 0,96, chứng chỉ
   đếm tốt nhất 0,04, chuẩn bị tất cả −0,02. Census gap đếm 0,0628 dù
   ngưỡng được chọn bằng hindsight từng task.
7. **Đo bottleneck không khớp đối chứng thì sai dấu**: hai tầng (tuyến
   dễ/khó) hiệu ứng thật +0,10 cả hai, ước lượng ngây thơ −0,38, matched
   +0,10 exact; census 4000 cấu hình hai tầng, ngây thơ sai dấu 242/4000
   (~6%) ngay cả khi hiệu ứng thật luôn dương.
8. **Mật độ tín hiệu giáo viên**: lật một bit chứng chỉ đổi hành động tối
   ưu ở 32,87% cặp (trạng thái, nút); dọc một episode tối ưu có trung
   bình 2,95 tín hiệu lật (tối đa 6) so 1 bit outcome mỗi episode.
9. **Chứng chỉ chuyển giao, bảng thuộc lòng thì không**: đổi nhãn nút
   (cùng cấu trúc, bề mặt lạ) — tối ưu 0,6389, chứng chỉ bottleneck
   0,6389, chính sách state→action thuộc lòng sụp còn 0,1139, ngang mức
   commit ngay.
10. **Giá trị của xác minh**: chuẩn bị không quan sát được, 3 bottleneck
    hệ số 1/5 — `q=0,5`: commit mù 0,4880, verify miễn phí 0,6272, verify
    giá 0,10 còn 0,5272; `q=0,8`: mù 0,7956, verify@0,02 0,8822; `q=1`
    giá trị verify đúng 0. Xác minh đáng giá nhất khi chuẩn bị *vừa*
    không chắc *vừa* quan trọng.

## Chạy

```bash
python3 -m unittest discover -s tests   # 23 test, ~8 giây
python3 -m benchmarks.bench             # 10 bảng, ~32 giây
```

## English summary

Exact rational model of readiness bottlenecks for long-horizon agents,
self-formalised from the Bottleneck Certificates abstract
(arXiv:2612.38589; abstract only, no reproduction of the paper's
benchmarks or distillation pipeline). Prerequisites form a DAG; the state
is the verified-completed subset; committing succeeds with a
route-dependent probability where each missing bottleneck multiplies its
route by a rational factor (factor 1 = decoy). Finite-horizon DP over
subsets gives the exact optimum; restricted policies (commit-now,
prepare-all, one-step myopic, count-only certificate, named-bottleneck
certificate, noisy certificate) are evaluated exactly. Findings: the
named-bottleneck certificate is optimal on 300/300 census tasks at base
costs but its gap grows to 0.647 when preparation costs scale ×8 --
readiness without economics hurts, and the optimum often prepares a
strict subset of bottlenecks; one-step myopic outcome signals fall into
bundle traps (first preparation alone loses money, the bundle of four is
worth 6.4x commit-now); premature commitment is rational near deadlines
(optimal first action flips from prepare 181/200 at H=8 to commit/abandon
at H=1); a 5% false-positive "ready" certificate already costs ~11% of
value; compressing the certificate to a count is catastrophic with
decoys (0.04 vs 0.96); naive bottleneck-effect estimates have the wrong
sign in ~6% of two-stratum configurations while matched controls recover
the effect exactly; certificate-bit preference flips change the optimal
action in 32.9% of state-node pairs (~2.95 signals per episode vs one
outcome bit); the certificate policy transfers perfectly under node
relabelling while a memorised state-action table collapses to commit-now
level; verification of uncertain preparation is worth most at
intermediate success probability and exactly zero at q=1.

## Giấy phép

MIT — xem `LICENSE`.
