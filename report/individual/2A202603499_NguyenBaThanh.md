# Báo cáo Day 22 · Nhánh AV · Nguyễn Bá Thành · 2A202603499

Môi trường: Python 3.11.9, numpy 2.4.6, máy 12th Gen Intel(R) Core(TM) i7-12700H. Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`, `python run_all.py reliability`.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, seed 0–4 (từ `results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---|---|---|---|---|---|
| easy | 0 | 2 | 0 | 40 | 105 | 2710 |
| hard | 0 | 4 | 20 | 125 | 215 | 4351 |

Nhận xét (vì sao precision thấp dù recall cao):

- **Về âm tính giả (FN):** Giai đoạn gây mất nhiều vật thể có nhãn nhất là `box_or_merge` (40/42 FN ở mức `easy`, chiếm 95.24%; và 125/149 FN ở mức `hard`, chiếm 83.89%). Nguyên nhân là các cụm điểm bị gộp chung với vật thể hoặc chướng ngại lân cận, hoặc chỉ nhìn thấy một góc nhỏ của xe khiến hộp L-shape khớp lệch tâm quá ngưỡng `max_dist = 2.0` m. Ở mức `hard` (mật độ vật thể dày hơn và nhiễu 0.06 m), lỗi `size_filter` cũng tăng từ 0 lên 20 FN do các cụm bị dính vào tường/xe khác tạo hộp vượt quá kích thước cho phép (`max_len`, `max_wid`, `max_area`), hoặc cụm quá thưa làm hộp nhỏ hơn ngưỡng tối thiểu. Ngược lại, `FN ground = 0` ở cả hai mức chứng tỏ RANSAC 300 vòng với `ground_dist = 0.15` m và `h_min = 0.25` m tách mặt đường phẳng rất sạch mà không nuốt mất vật thể.
- **Về dương tính giả (FP) và lý do precision thấp dù recall cao:** Pipeline cổ điển (tách mặt đất → gom cụm hình học → khớp hộp L-shape → lọc kích thước) hoàn toàn **không có bộ phân loại ngữ nghĩa (class-agnostic)**. Trong cảnh mô phỏng có rất nhiều cột điện (120 cột ở `easy`, 200 cột ở `hard`) và mặt tường toà nhà không mang nhãn giao thông, nhưng chúng vẫn nằm trên mặt đường và có kích thước lọt qua bộ lọc hình học `box`, tạo ra hàng nghìn `FP clutter` (2710/2815 FP ≈ 96.27% ở `easy` và 4351/4566 FP ≈ 95.29% ở `hard`), cộng thêm một lượng `FP near_object` (105 ở `easy`, 215 ở `hard`) khi thân xe dài bị tách thành nhiều mảnh cụm rời nhau. Vì tổng FP lớn gấp hơn 12 lần TP (ví dụ trên `easy` toàn bộ seed 0–4: TP = 210, FP = 2815, FN = 42), recall đạt cao (`0.833333`) nhưng precision bị kéo xuống rất thấp (`0.069421`).

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Dẫn 6 dòng tiêu biểu từ `results.json["sweep"]["mean_over_seeds"]` (trung bình trên seed 0–4):

| Mức | Thuật toán | `cluster_dist` (m) | `ground_dist` (m) | Precision | Recall | mean IoU | Recall@0.5m | ms/frame |
|---|---|---|---|---|---|---|---|---|
| easy | grid | 0.2 | 0.15 | 0.046224 | 0.874750 | 0.413000 | 0.393858 | 48.90 |
| easy | grid | 0.3 | 0.08 | 0.069275 | 0.830319 | 0.628443 | 0.526704 | 42.80 |
| easy | grid | 0.3 | 0.15 | 0.069116 | 0.830319 | 0.628134 | 0.526704 | 44.15 |
| easy | grid | 0.3 | 0.30 | 0.069329 | 0.830319 | 0.626957 | 0.530626 | 44.83 |
| easy | grid | 0.5 | 0.15 | 0.085031 | 0.760448 | 0.825332 | 0.645185 | 40.03 |
| hard | dbscan | 0.3 / 0.5 / 0.8 | 0.15 | 0.057342 / 0.075408 / 0.076544 | 0.788349 / 0.698570 / 0.583253 | 0.314245 / 0.524939 / 0.679526 | 0.320068 / 0.379145 / 0.432270 | 164.17 / 186.53 / 225.40 |

Tham số nào quan trọng hơn, và khoảng cách gom cụm nhỏ / lớn gây lỗi gì:

- **Tham số quan trọng hơn:** **Khoảng cách gom cụm (`cluster_dist`)** tác động mạnh hơn rất nhiều so với ngưỡng mặt đường (`ground_dist`). Cụ thể, khi cố định `grid` với `cluster_dist = 0.3` m ở mức `easy` và đổi `ground_dist` từ `0.08` → `0.15` → `0.30` m, recall giữ nguyên ở `0.830319`, precision chỉ dao động nhẹ quanh `0.0691–0.0693` và mean IoU chỉ đổi từ `0.628443` xuống `0.626957` (do mặt đường tổng hợp phẳng và pipeline đã có thêm bước cắt độ cao `h_min = 0.25` m). Ngược lại, khi cố định `ground_dist = 0.15` m và tăng `cluster_dist` của `grid` từ `0.2` → `0.3` → `0.5` m, mean IoU tăng gấp đôi từ `0.413000` lên `0.825332`, precision gần gấp đôi từ `0.046224` lên `0.085031`, trong khi recall giảm từ `0.874750` xuống `0.760448` (ở mức `hard` với `dbscan`, recall còn giảm mạnh hơn từ `0.788349` xuống `0.583253`).
- **Khoảng cách gom cụm quá nhỏ (`0.2` m cho grid, `0.3` m cho DBSCAN):** Gây hiện tượng **tách mảnh vật thể (over-segmentation / splitting)**. Một chiếc ô tô ở xa có tia LiDAR thưa bị vỡ thành 2–3 cụm nhỏ: một mảnh vẫn khớp được tâm trong bán kính 2 m (giữ recall@2m cao nhưng hộp bị cụt nên `mean_iou` chỉ đạt ~`0.31–0.41` và `recall_0.5` rất thấp), còn các mảnh thừa xung quanh biến thành `FP near_object` làm giảm mạnh precision, hoặc cụm quá ít điểm bị loại thành `FN cluster`.
- **Khoảng cách gom cụm quá lớn (`0.5` m cho grid với vùng lân cận 8 ô `reach=1`, hoặc `0.8` m cho DBSCAN):** Giúp gom trọn toàn bộ các mặt của một chiếc xe nên hộp L-shape khớp rất sát kích thước thật (`mean_iou` tăng vọt lên `0.823–0.827` ở `easy`), nhưng lại gây **gộp nhầm nhiều vật ở gần nhau (under-segmentation / merging)**. Hai xe đi sát nhau hoặc xe đỗ gần cột/tường bị nối thành một cụm khổng lồ: tâm hộp bị kéo lệch khỏi tâm thật (`FN box_or_merge`) hoặc hộp vượt ngưỡng kích thước tối đa bị loại bởi `size_filter` (`FN size_filter`), khiến recall sụt giảm rõ rệt, đặc biệt trong cảnh đông đúc `hard`.

## 3. Grid và DBSCAN

So sánh ở cấu hình mặc định gần nhau (`ground_dist = 0.15` m, `grid` với `cell = 0.3` m và `dbscan` với `eps = 0.5` m, trung bình seed 0–4 từ `results.json["sweep"]["mean_over_seeds"]`):

| Thuật toán | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|
| grid (easy) | 0.3 | 0.069116 | 0.830319 | 0.628134 | 44.15 |
| dbscan (easy) | 0.5 | 0.075121 | 0.822871 | 0.673657 | 141.39 |
| grid (hard) | 0.3 | 0.073237 | 0.708114 | 0.485337 | 60.73 |
| dbscan (hard) | 0.5 | 0.075408 | 0.698570 | 0.524939 | 186.53 |

*(Ghi chú: nếu so ở cùng con số khoảng cách `0.5` m với `ground_dist = 0.15` m trên `easy`, `grid 0.5` m đạt P = `0.085031`, R = `0.760448`, mean IoU = `0.825332`, `40.03` ms/frame vì `grid` nối 8 ô lân cận `reach=1` tương đương bước nhảy đường chéo tới `2 * 0.5 * sqrt(2) ≈ 1.41` m, gần với `dbscan 0.8` m có P = `0.087404`, R = `0.790866`, mean IoU = `0.823230`, `169.55` ms/frame).*

Nhận xét:

- **Về tốc độ:** `grid` nhanh hơn `dbscan` khoảng **3.1 đến 4.2 lần** (`44.15` ms so với `141.39` ms ở `easy`; `60.73` ms so với `186.53` ms ở `hard`). Lý do là `cluster_grid` lượng tử hoá toạ độ `(x, y)` vào lưới ô vuông và gom thành phần liên thông bằng Union-Find trực tiếp trên số ô hữu hạn, trong khi `dbscan` phải truy vấn lân cận bán kính `eps` cho từng điểm và duyệt lan truyền đồ thị theo mật độ điểm.
- **Về chất lượng:** Ở cặp cấu hình tương đương (`grid 0.3` m vs `dbscan 0.5` m), `dbscan` cho chất lượng hình dạng hộp tốt hơn (`mean_iou` cao hơn `+0.0455` ở `easy` và `+0.0396` ở `hard`) cũng như precision nhỉnh hơn (`0.075121` vs `0.069116` ở `easy`) với mức giảm recall không đáng kể (`< 0.01`). Nguyên nhân là `dbscan` dùng khoảng cách Euclid đẳng hướng và phân biệt điểm lõi (`min_pts = 4`) với nhiễu rải rác, còn `grid` phụ thuộc ranh giới cắt ô vuông (bất đẳng hướng giữa hướng trục và hướng chéo). Tuy nhiên, xét ràng buộc thời gian thực của xe tự hành (LiDAR thường quét ở 10–20 Hz, tức ngân sách 50–100 ms/khung), `grid` là lựa chọn thực tế hơn hẳn trên CPU đơn luồng.

## 4. L-shape và hộp thẳng trục (AABB)

Từ `results.json["boxes"]` (tổng hợp trên seed 0–4, cùng tập cụm đầu vào):

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---|---|
| easy | 0.629511 | 0.607528 |
| hard | 0.483848 | 0.483875 |

Khi nào L-shape không giúp:

- Ở mức `easy` (ít vật thể, nhiễu điểm nhỏ `0.02` m), hai cạnh vuông góc của thân xe hiện rõ nên L-shape ước lượng đúng góc xoay `yaw` và ôm sát thân xe, giúp `mean_iou` tăng từ `0.607528` (AABB, 210 TP) lên `0.629511` (L-shape, 210 TP), tức cải thiện `+0.021983` (+2.20 điểm phần trăm).
- Sang mức `hard`, lợi thế của L-shape biến mất hoàn toàn (`0.483848` với 361 TP so với `0.483875` của AABB với 362 TP). **L-shape không giúp ích (thậm chí kém ổn định hơn AABB) trong 4 tình huống:**
  1. **Vật thể vốn đã song song với trục toạ độ xe (`yaw ≈ 0` hoặc `±π/2`):** Khi xe phía trước chạy thẳng cùng làn, AABB đã trùng với hướng thật của xe.
  2. **Chỉ nhìn thấy một mặt duy nhất hoặc cụm quá thưa/xa:** Khi LiDAR chỉ chiếu trúng mặt đuôi xe (thiếu cạnh bên tạo chữ L) hoặc đối tượng đối xứng/nhỏ như người đi bộ (`0.6 × 0.6` m) và xe đạp, tiêu chí `closeness` dễ bám vào nhiễu cạnh và xoay hộp sai hướng.
  3. **Nhiễu đo lớn (`noise = 0.06` m ở `hard`):** Bề mặt điểm bị dày lên làm đỉnh cực đại của hàm điểm `1 / max(min(d1, d2), d0)` bị nhiễu, ước lượng lệch góc `yaw`, kéo theo hộp bao bị phình rộng.
  4. **Cụm bị tách mảnh hoặc gộp dính vật lân cận (clutter/xe khác):** Khi cụm điểm không còn mang hình chữ L của một chiếc xe đơn lẻ, việc cố xoay hộp theo biên cụm không cải thiện được phần giao diện tích với nhãn thật.

## 5. Lỗi cảm biến

Recall theo loại lỗi trên dữ liệu tổng hợp (`results.json["faults"]`, mức `easy`, seed 0–4, 252 nhãn khả kiến):

| Điều kiện lỗi (`fault`) | Mức độ (`level`) | TP | FP | FN | Precision | Recall | mean IoU | Độ giảm Recall (`recall_drop`) |
|---|---|---|---|---|---|---|---|---|
| `none` (sạch) | 0.0 | 210 | 2815 | 42 | 0.069421 | 0.833333 | 0.629511 | 0.000000 |
| `noise` | 0.05 m | 207 | 2928 | 45 | 0.066029 | 0.821429 | 0.583552 | 0.011904 |
| `noise` | 0.10 m | 201 | 2885 | 51 | 0.065133 | 0.797619 | 0.510740 | 0.035714 |
| `noise` | 0.20 m | 157 | 2715 | 95 | 0.054666 | 0.623016 | 0.358077 | 0.210317 |
| `dropout` | 0.25 | 209 | 3029 | 43 | 0.064546 | 0.829365 | 0.564054 | 0.003968 |
| `dropout` | 0.50 | 186 | 3049 | 66 | 0.057496 | 0.738095 | 0.478848 | 0.095238 |
| `dropout` | 0.75 | 107 | 1626 | 145 | 0.061743 | 0.424603 | 0.295125 | 0.408730 |
| `sector` | 90.0° | 153 | 2076 | 99 | 0.068641 | 0.607143 | 0.604395 | 0.226190 |

Lỗi nào làm recall giảm mạnh nhất, vì sao:

- **Lỗi làm recall giảm mạnh nhất** là **`dropout` 0.75 (mất ngẫu nhiên 75% số điểm LiDAR)**: recall sụt từ `0.833333` xuống chỉ còn `0.424603` (mức giảm `recall_drop = 0.408730`, mất gần một nửa số vật thể phát hiện được, đồng thời `mean_iou` cũng rơi sâu từ `0.629511` xuống `0.295125`). Các lỗi nặng tiếp theo là mất cung mù `sector 90°` (`recall = 0.607143`, giảm `0.226190` — xấp xỉ đúng 1/4 góc quét 360° bị mù hoàn toàn nhưng các vật ngoài cung mù vẫn nguyên vẹn nên `mean_iou` giữ được `0.604395`) và nhiễu toạ độ lớn `noise 0.20` m (`recall = 0.623016`, giảm `0.210317`).
- **Giải thích cơ chế:** Khi mất 75% điểm, mật độ điểm trên các vật thể ở trung và xa giảm xuống dưới ngưỡng sống còn của ba tầng lọc liên tiếp: (1) số điểm còn lại trên xe không đủ tạo thành cụm có `min_pts = 8` trong `cluster_grid` (`FN cluster`), (2) các điểm thưa bị đứt quãng qua các ô lưới `cell = 0.3` m khiến một xe bị vỡ thành các cụm tí hon rời rạc, và (3) dù gom được cụm nhỏ ở một góc xe, chiều cao/chiều dài đo được từ vài điểm sót lại không đạt ngưỡng `min_hgt = 0.8` m hoặc `min_len = 0.3` m của bộ lọc kích thước (`FN size_filter`), hoặc tâm hộp bị kéo lệch khỏi tâm thật.

Q5b (Bonus C — Cờ giám sát độ tin cậy `reliability_flag`, lấy số từ `results.json["reliability"]` và `results/reliability.csv`):

- **Ngưỡng chọn trên tập dev (seed 0–2)** với số điểm chuẩn `nominal_points = 19480.0` và hệ số tối ưu `k = 0.6` (`score = 0.587963`):
  - `point_retention`: `degraded = 0.751466`, `unreliable = 0.600000`
  - `ground_inlier_ratio`: `degraded = 0.282477`, `unreliable = 0.231091`
  - `fusion_match_rate`: `degraded = 0.558000`, `unreliable = 0.558000`
- **Tỉ lệ gắn cờ trên tập held-out (seed 3–4, 12 khung/điều kiện):**
  - `none 0.0` (dữ liệu sạch): `held_flagged = 0.166667` (`held_unreliable = 0.166667`)
  - `noise 0.05`: `held_flagged = 0.166667` (`held_unreliable = 0.166667`)
  - `noise 0.10`: `held_flagged = 0.416667` (`held_unreliable = 0.166667`)
  - `noise 0.20`: `held_flagged = 1.000000` (`held_unreliable = 1.000000`) — phát hiện nhờ `ground_inlier_ratio` sụt mạnh khi mặt đất nhiễu 20 cm.
  - `dropout 0.25`: `held_flagged = 0.500000` (`held_unreliable = 0.166667`)
  - `dropout 0.50`: `held_flagged = 1.000000` (`held_unreliable = 1.000000`) — phát hiện nhờ `point_retention < 0.6`.
  - `dropout 0.75`: `held_flagged = 1.000000` (`held_unreliable = 1.000000`)
  - `sector 90.0°`: `held_flagged = 0.583333` (`held_unreliable = 0.333333`) — mất cung 90° chỉ làm giảm ~25% tổng điểm (quanh ngưỡng `degraded = 0.751466`), nên không bắt được 100% các khung nếu không theo dõi phân bố góc phương vị.
  - `extrinsic 0.1 m / 2°`: `held_flagged = 0.583333` (`held_unreliable = 0.583333`)
  - `extrinsic 0.2 m / 5°`: `held_flagged = 0.916667` (`held_unreliable = 0.916667`) — đám mây điểm LiDAR không đổi nhưng `fusion_match_rate` tụt xuống dưới `0.558` giúp phát hiện lệch hiệu chuẩn camera–LiDAR.
- **Tỉ lệ báo động giả trên dữ liệu sạch (held-out seed 3–4):** `false_alarm_clean_easy_held = 0.166667` (2/12 khung) trên cảnh `easy` sạch và `false_alarm_clean_hard_held = 0.250000` (3/12 khung) trên cảnh `hard` sạch (do số hộp camera trong một khung ít, chỉ cần camera bỏ sót ngẫu nhiên `miss_rate = 0.10` hoặc che khuất 1–2 xe là `fusion_match_rate` rơi xuống dưới `0.558`).

## 6. Đề xuất cấu hình và rủi ro còn lại

- Tiêu chí chọn (chỉ dùng seed 0–2): Tối đa hoá điểm **F1** (tính từ Precision trung bình và Recall trung bình trên tập tuning dev `seeds = [0, 1, 2]`, theo đúng `python run_all.py select` và `results.json["sweep"]["dev_select"]`).
- Cấu hình chọn: easy dùng `cluster = dbscan`, `cluster_dist = 0.8` m, `ground_dist = 0.15` m (trên dev seed 0–2 đạt P = `0.082967`, R = `0.774494`, F1 = `0.149878`, mean IoU = `0.824073`); hard dùng `cluster = grid`, `cluster_dist = 0.5` m, `ground_dist = 0.30` m (trên dev seed 0–2 đạt P = `0.083293`, R = `0.620244`, F1 = `0.146863`, mean IoU = `0.696846`).
- Số đo held-out seed 3–4 (P / R / F1 / mean IoU):
  - **easy (`dbscan`, `0.8` m, `ground_dist = 0.15` m):** P = `0.094060`, R = `0.815422`, F1 = `0.168664`, mean IoU = `0.821965` (thời gian `171.12` ms/frame).
  - **hard (`grid`, `0.5` m, `ground_dist = 0.30` m):** P = `0.071250`, R = `0.500000`, F1 = `0.124726`, mean IoU = `0.681258` (thời gian `51.50` ms/frame).
- Một rủi ro còn lại khi đưa lên xe thật: **Suy biến trên mặt đường không phẳng và giao thông đông đúc do giả định một mặt phẳng RANSAC toàn cục kết hợp gom cụm khoảng cách lớn không ngữ nghĩa.** Trên đường thực tế có dốc lên/xuống cầu, mặt đường cong, vỉa hè hoặc xe phanh chúi đầu, một mặt phẳng RANSAC đơn lẻ sẽ cắt lẹm vào bánh/thân xe ở xa (gây mất vật thể hoặc nuốt chướng ngại thấp) hoặc để sót mảng lớn mặt đường dốc thành vật cản giả khiến xe phanh gấp. Đồng thời, khoảng cách gom cụm lớn (`grid 0.5` m hay `dbscan 0.8` m) dễ gộp người đi bộ đứng cạnh ô tô đỗ/cột điện thành một hộp quá cỡ rồi bị `size_filter` xoá mất (như thấy ở `hard` held-out khi recall chỉ còn `0.500000`), gây nguy cơ bỏ sót người tham gia giao thông dễ tổn thương (VRU).

## 7. Lệch ngoại tham số camera

Tính độ lệch ngang trên mặt đất/vật thể khi camera bị lệch góc quay `yaw = 2°` ở khoảng cách `Z = 30` m:

$$\Delta x = Z \cdot \tan(\Delta \psi) = 30 \cdot \tan(2^\circ) \approx 30 \times 0.03492077 \approx 1.0476\text{ m} \approx 1.05\text{ m}$$

(Trên ảnh với tiêu cự `fx = 1000` px của `cam01`, độ dịch pixel gần trục quang học là `fx * tan(2°) ≈ 34.92` px, khớp sát với dòng `dt = 0.0` m, `yaw = 2.0°` trong `extrinsic.csv` có `px_median = 34.985280` px).

Đối chiếu hai cấu hình mức `easy` từ `results/extrinsic.csv` (so với chuẩn không lệch `dt = 0.0` m, `yaw = 0.0°` có lệch `0.0` px, IoU 2D = `1.0`, recall = `0.780488`, precision = `0.923077`):

- Kết quả tính tay (m): 1.0476 m (xấp xỉ 1.05 m, theo công thức `30 * tan(2°)`)
- Số đo thực nghiệm: Ở cấu hình easy `(0.1 m, 2°)`, lệch pixel trung vị `px_median` = `39.865080` px (`px_p90` = `43.563458` px), IoU 2D trung bình `mean_iou_2d` = `0.439167`, recall sau hợp nhất trong FOV `fusion_recall_fov` = `0.528455`, precision sau hợp nhất trong FOV `fusion_precision_fov` = `0.783133` (`cam_match_rate` = `0.566667`). Ở cấu hình easy `(0.2 m, 5°)`, lệch pixel trung vị `px_median` = `97.084782` px (`px_p90` = `104.092698` px), IoU 2D trung bình `mean_iou_2d` = `0.165041`, recall sau hợp nhất trong FOV `fusion_recall_fov` = `0.268293`, precision sau hợp nhất trong FOV `fusion_precision_fov` = `0.417722` (`cam_match_rate` = `0.300000`).

Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°:

- Với toạ độ điểm trong hệ camera $(X, Y, Z)$, toạ độ ảnh chuẩn hoá xấp xỉ $u \approx f_x \frac{X}{Z} + c_x$.
- **Sai số tịnh tiến $\Delta t$** cộng trực tiếp vào tử số: độ lệch pixel $\Delta u_{\text{trans}} \approx f_x \frac{\Delta t}{Z}$ **tỉ lệ nghịch với chiều sâu $Z$** (và sai số vị trí 3D cố định chỉ đúng bằng $0.1\text{–}0.2$ m ở mọi khoảng cách). Ở $Z = 30$ m với $f_x = 1000$, $\Delta t = 0.2$ m chỉ gây lệch khoảng $1000 \times 0.2 / 30 \approx 6.7$ px. Thực nghiệm trong `results/extrinsic.csv` (`easy`, `dt = 0.2` m, `yaw = 0°`) xác nhận `px_median` chỉ là `9.679234` px (`13.641909` px cho vật `< 20` m và giảm còn `6.270495` px cho vật `>= 20` m), giữ được `mean_iou_2d = 0.829230`, `fusion_recall_fov = 0.772358` và `fusion_precision_fov = 0.913462` (hầu như không suy giảm).
- **Ngược lại, sai số góc quay $\Delta \psi$** làm dịch tia nhìn một góc hằng số: độ lệch không gian $\Delta X \approx Z \tan(\Delta \psi)$ **phóng đại tuyến tính theo khoảng cách $Z$** (ở 30 m lệch 1.05 m với $2^\circ$ và 2.62 m với $5^\circ$), khiến độ lệch trên ảnh $\Delta u_{\text{rot}} \approx f_x \tan(\Delta \psi)$ **không hề giảm khi ra xa** (~`35` px ở $2^\circ$ và ~`87.5` px ở $5^\circ$ tại mọi cự ly, thấy rõ qua `px_median_lt20m = 87.468070` px và `px_median_ge20m = 87.466916` px khi `dt = 0, yaw = 5°`). Ở cự ly xa, kích thước hộp 2D của chiếc xe trên ảnh thu nhỏ lại chỉ còn vài chục pixel nhưng vẫn bị dịch đi 35–97 px, làm `mean_iou_2d` rơi xuống dưới ngưỡng ghép `0.3` (`0.165041`), khiến bước hợp nhất bác bỏ nhầm hàng loạt hộp xe thật của LiDAR (`fusion_recall_fov` sụt từ `0.780488` xuống `0.268293`).

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv` (phạm vi trong tầm nhìn camera `scope = fov`, ngưỡng `iou_thr = 0.3`):

| Mức | Phạm vi | Precision trước | Precision sau | Recall trước | Recall sau | TP (trước → sau) | FP (trước → sau) | FN (trước → sau) |
|---|---|---|---|---|---|---|---|---|
| easy | `fov` | 0.087175 | 0.923077 | 0.845528 | 0.780488 | 104 → 96 | 1089 → 8 | 19 → 27 |
| hard | `fov` | 0.096311 | 0.916667 | 0.743083 | 0.608696 | 188 → 154 | 1764 → 14 | 65 → 99 |

*(Trên toàn cảnh 360° `scope = all`, do các phát hiện LiDAR ngoài FOV của `cam01` được giữ nguyên không lọc, precision tăng nhẹ từ `0.069421` lên `0.104339` ở `easy` và từ `0.073270` lên `0.104041` ở `hard`, còn recall giảm từ `0.833333` xuống `0.801587` ở `easy` và từ `0.707843` xuống `0.641176` ở `hard`).*

Nhận xét về giả định camera giả lập (lạc quan):

- Trong tầm nhìn camera (`fov`), hợp nhất muộn lọc bỏ gần như toàn bộ dương tính giả `clutter` (FP giảm từ `1089` xuống `8` ở `easy` và từ `1764` xuống `14` ở `hard`), đẩy precision tăng vọt hơn 10 lần ở `easy` (`0.087175` → `0.923077`) và gần 9.5 lần ở `hard` (`0.096311` → `0.916667`). Đổi lại, recall giảm mất `0.065040` ở `easy` (`0.845528` → `0.780488`) và giảm `0.134387` ở `hard` (`0.743083` → `0.608696`).
- **Vì sao kết quả này lạc quan hơn thực tế:** Bộ phát hiện camera trong `camera_detections` được sinh trực tiếp từ nhãn thật (`vis`) chiếu lên ảnh cộng nhiễu cạnh Gauss `pixel_sigma = 4.0` px và tỉ lệ bỏ sót `miss_rate = 0.10`, hoàn toàn **không sinh bất kỳ phát hiện dương tính giả 2D nào** (`0` hallucinated camera FP). Trên xe thật, detector 2D trên ảnh có thể nhận nhầm hình ô tô/người in trên biển quảng cáo, bóng phản chiếu kính, hoặc hộp 2D của một xe thật ở gần vô tình chồng lấp theo tia nhìn (frustum) lên một cụm rác LiDAR ở xa phía sau, khiến nhiều FP của LiDAR vẫn lọt qua. Chiều ngược lại, cơ chế chỉ giữ hộp LiDAR được camera xác nhận làm hệ thống thừa hưởng luôn mọi lỗi bỏ sót (`miss_rate = 10%` dưới điều kiện chuẩn, và còn tệ hơn nhiều khi chói nắng, ban đêm, mưa sương hoặc che khuất một phần) cũng như lỗi lệch IoU 2D khi hộp LiDAR bị gộp/tách mảnh ở cảnh `hard`.

Độ trễ toàn pipeline (`results.json["latency"]`, gộp 30 khung trên seed 0–4 cho mỗi mức):

| Mức | Thuật toán | Trung bình `ms_mean` (ms) | Trung vị `ms_p50` (ms) | Phân vị 95 `ms_p95` (ms) |
|---|---|---|---|---|
| easy | `grid` | 53.78 | 54.54 | 63.18 |
| easy | `dbscan` | 147.26 | 150.14 | 170.72 |
| hard | `grid` | 68.67 | 67.91 | 83.12 |
| hard | `dbscan` | 192.43 | 194.42 | 225.98 |

*(Bước hợp nhất muộn `fusion` chỉ tốn thêm trung bình `13.161` ms, `p95 = 20.778` ms. Như vậy `grid` đạt p50 `54.54–67.91` ms và p95 `63.18–83.12` ms, đáp ứng được chu kỳ LiDAR 10 Hz = 100 ms, trong khi `dbscan` có p50 `150.14–194.42` ms và p95 tới `170.72–225.98` ms, vượt quá ngân sách thời gian thực 10 Hz trên một luồng CPU).*

## Bonus (nếu làm)

**Lựa chọn C · Cờ tin cậy (`reliability_flag` trong `lidarlab/reliability.py`):**

Đã cài đặt hoàn chỉnh hàm `reliability_flag(frame_stats, thresholds)` kết hợp ba tín hiệu rẻ (`point_retention`, `ground_inlier_ratio`, `fusion_match_rate`) theo quy tắc phần tử tệ nhất thắng (`UNRELIABLE` > `DEGRADED` > `NORMAL`, bỏ qua tín hiệu `None`), chạy `python run_all.py reliability` để tối ưu ngưỡng trên tập dev `seeds = [0, 1, 2]` và đánh giá trên tập held-out `seeds = [3, 4]` (xuất `results/reliability.csv` và `results.json["reliability"]`).

Tổng hợp kết quả chính trên tập held-out (chi tiết đầy đủ đã trình bày tại mục **Q5b** ở Câu 5):
- Cờ phát hiện đạt **100% (`held_flagged = 1.000000`, `held_unreliable = 1.000000`)** đối với các lỗi nghiêm trọng: nhiễu mặt đất lớn `noise 0.20` m, rớt điểm `dropout 0.50` và `dropout 0.75`.
- Với lỗi lệch ngoại tham số camera–LiDAR (đám mây điểm hoàn toàn sạch, chỉ có `fusion_match_rate` phản ứng), cờ bắt được **58.33% (`0.583333`)** ở mức lệch nhẹ `0.1 m / 2°` và **91.67% (`0.916667`)** ở mức lệch nặng `0.2 m / 5°`.
- Với lỗi che khuất một góc quét `sector 90°`, cờ gắn nhãn **58.33% (`0.583333`)** số khung (`0.333333` ở mức `UNRELIABLE`).
- Tỉ lệ báo động giả trên dữ liệu sạch held-out là **`0.166667`** (2/12 khung) ở cảnh `easy` và **`0.250000`** (3/12 khung) ở cảnh `hard`, chủ yếu do biến động ngẫu nhiên của `fusion_match_rate` trên các khung có ít vật thể trong FOV camera.

## Ghi nhận hỗ trợ

Đã sử dụng trợ lý AI (Antigravity) để hỗ trợ đọc hiểu cấu trúc mã nguồn `lidarlab`, kiểm tra công thức hình học (đổi trục ONCE, RANSAC + bình phương tối thiểu, gom cụm DBSCAN, khớp hộp L-shape, cắt đa giác Sutherland-Hodgman, chiếu camera có méo OpenCV, IoU 2D và cờ tin cậy Bonus C), chạy kiểm thử `pytest` / `verify.py --rerun` và đối chiếu số liệu thực nghiệm cho báo cáo. Toàn bộ mã nguồn và kết quả đã được kiểm chứng lại bằng bộ test tự động.
