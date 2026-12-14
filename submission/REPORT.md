# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202604030
- **Họ và tên:** Trần Trọng Đạt
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Recall nhóm đêm mưa có thể sẽ bị lạc quan quá mức và cao hơn thực tế vì chia tập ngẫu nhiên dẫn đến rò rỉ khi tập train và validation có thể có dữ liệu gần giống nhau hoặc thuộc cùng 1 khung cảnh. |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Trộn dữ liệu sinh không kiểm chứng không chắc đảm bảo cải thiện recall đêm mưa vì nhãn có thể bị sai hoặc sót vật, các mẫu gần trùng có thể khiến dữ liệu ít đa dạng, các mẫu được sinh có thể bị rò rỉ nếu giống cảnh dùng để evaluate. Recall bàn ngày cũng có thể giảm vì mô hình học bị nhiễu và bị lệch phân phới nếu sinh quá nhiều dữ liệu đêm mưa. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không đem lại lượng thông tin mới mà có thể làm mất thông tin cũ vì cùng 24 khung đó nếu bị sample lại quá nhiều có thể khiến vector đầu vào bị thiên hướng sang 24 khung đó và khiến mô hình học thiên kiến 24 khung đó thay vì tất cả khung độc lập, Recall của đêm có thể tăng nhưng Recall ban ngày có thể giảm. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Thêm nhiễu thống kê của log đêm mưa thật có ích hơn, vì môi trường thực có thể không thể tái hiện lại các loại nhiễu trên khoảng rộng khiến mô hình giảm hiệu năng học cho các tình huống không thể xảy ra. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | Tăng alpha lên rất cao khiến mô hình tiếp xúc nhiều với dữ liệu đêm mưa nhưng có thể làm giảm recall ban ngày vì mô hình tiếp xúc với dữ liệu thật với tỉ lệ nhỏ hơn. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = 98,33%, đêm mưa `night_rain` = 58,33%, `macro_recall` = 86,81%.
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = 72,73%, độ thổi phồng `optimism_gap` = +14,39 điểm phần trăm.
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`): Recall toàn tập là 89,87% nhưng đêm mưa chỉ đạt 58,33%. Ban ngày chiếm 360/612 mẫu nên điểm tổng che khuất nhóm khó. Khi chia sai theo khung, 432/432 khung val thuộc cảnh đã xuất hiện trong train, làm Recall đêm mưa tăng giả lên 72,73%. Chia theo cảnh không có cảnh chung.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 | Dữ liệu sinh cần được lọc nhãn, rò rỉ và trùng lặp trước khi huấn luyện |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 60 thiếu vật, 60 lệch hộp và 60 vật ma; còn 460 mẫu | Precision mẫu sạch trên tập kiểm tay = 100% trên 41 mẫu được giữ trong tập kiểm tay; tỷ lệ loại đúng mẫu bẩn là 100% |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 25 mẫu rò rỉ và 103 mẫu trùng; còn 332 mẫu | Sau đó chọn 140 mẫu bất định cao theo ngân sách và hạn mức từng lớp |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | 215,27 | So với số lượt danh nghĩa = 852 lượt; nếu là 852 mẫu mới có trọng số bằng nhau thì ESS = 852. ESS ở đây được tính trên toàn bộ train, với trọng số 15 cho mẫu đêm mưa và 1 cho mẫu còn lại |

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = 27,66%, khoảng cách chuẩn L2 `mean_l2_gap` = 9,955439.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json` (`real_only`, `raw_sim`, `wide_dr`, `targeted_dr`): Recall đêm mưa / ban ngày lần lượt: real_only = 58,33% / 98,33%; raw_sim = 61,67% / 47,22%; wide_dr = 73,33% / 95,56%; targeted_dr = 96,67% / 95,00%. Targeted DR tăng Recall đêm mưa 35,00 điểm phần trăm so với raw_sim. Mô phỏng gốc lệch thang đo và thiếu mất tín hiệu, làm hại dữ liệu thật. Wide DR thêm nhiễu quá rộng nên kém hơn nhiễu khớp thống kê thật. Đã loại 9 mẫu NaN/Inf và 4 outlier, giữ 407 mẫu mô phỏng. F1 ban ngày của targeted_dr riêng là 93,44%, nên vẫn cần chọn tỷ lệ trộn có ràng buộc ở CP5

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = 0,20 (20%); các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): 0,30; 0,45; 0,65; 0,85. F1 tối thiểu cho phép là 93,79%; ở alpha = 0,30 F1 chỉ đạt 93,73% (nếu không có tỷ lệ nào bị loại, ghi `không có` và đối chiếu thêm `precision` ban ngày trong `candidate_v2.json`).
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = 0,60 (FPR ban ngày = 3,89%), sai số hiệu chuẩn `ECE` = 0,034990.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = 58,33%, F1 ban ngày = 97,79%.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = 56,67%, F1 ban ngày = 67,44%.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = 96,67% ở ngưỡng 0,50; sau hiệu chuẩn ngưỡng 0,60 là 91,67%, F1 ban ngày = 94,77% ở ngưỡng 0,50; ứng viên bàn giao sau hiệu chuẩn là 94,65%. Recall ban ngày sau hiệu chuẩn là 93,33%, giảm 5,00 điểm phần trăm so với v1, vượt mức 4 điểm phần trăm nếu kiểm tra lại ràng buộc Recall sau hiệu chuẩn. Pipeline chỉ áp dụng chọn tỷ lệ trước bước hiệu chuẩn nên cần kiểm định lại ứng viên trước phát hành.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành? Tập test lẫn ảnh sinh không đại diện cho dữ liệu vận hành thật và có thể chứa mẫu gần trùng. Chẳng hạn alpha = 0,45 có Recall test lẫn ảnh sinh 99,27% nhưng F1 ban ngày thật chỉ 91,80%, thấp hơn mức cho phép. Nếu chỉ nhìn đường này sẽ chọn quá nhiều dữ liệu tổng hợp
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa? B1 ở audit.optimism_gap trừ ngược, làm mức thổi phồng mang dấu sai. B2 ở label_trust.box_area không chặn từng cạnh âm, khiến hộp không hợp lệ vẫn có diện tích dương. B3 ở sim_adapt.channel_mean_std tính chung mọi chiều, làm mất thống kê từng kênh và căn chỉnh miền sai. B4 ở mixing.expected_calibration_error lấy trung bình đều các bin, khiến bin ít mẫu có ảnh hưởng quá lớn; đã sửa thành tổng có trọng số n_b/N

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn): Dự đoán 1 đúng: chia sai cho Recall đêm mưa 72,73% thay vì 58,33%, tăng giả 14,39 điểm phần trăm. Dự đoán 2 đúng: trộn chưa lọc làm Recall đêm mưa giảm còn 56,67% và F1 ban ngày còn 67,44%. Dự đoán 3 đúng ở ý không tạo thông tin độc lập: 852 lượt chỉ có ESS 215,27; cần làm rõ oversample không xóa thông tin cũ mà thay đổi trọng số, gây thiên lệch học. Dự đoán 4 đúng: targeted_dr đạt 96,67% Recall đêm mưa, hơn wide_dr 73,33%. Dự đoán 5 đúng nhưng chưa đủ chỉ số: alpha = 0,85 làm Recall ban ngày giảm từ 98,33% xuống 81,11% và F1 giảm từ 97,79% xuống 82,02%; cần theo dõi cả F1 và Precision thay vì chỉ Recall
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`: Phát lại log trên tập cảnh thật độc lập, gồm đêm mưa và ban ngày; kiểm tra bỏ sót, báo động giả, F1, Recall và ECE sau hiệu chuẩn. Chưa phát hành ứng viên CP5 hiện tại vì Recall ban ngày sau hiệu chuẩn giảm quá 4 điểm phần trăm. Cần chọn đồng thời alpha và ngưỡng dưới ràng buộc bảo vệ cuối cùng, rồi đánh giá trên dữ liệu chưa dùng để chọn mô hình. Thử thách build_v2_recipe đã lọc nhãn, khử trùng/rò rỉ, tạo ba bản Targeted DR, quét tỷ lệ và ngưỡng theo F1 đêm mưa trừ ECE với bảo vệ F1 ban ngày. Đánh giá công khai đạt 70/70, gồm 15/15 điểm xem trước thử thách; chưa có Release Pack E1–E5 nên chưa kết luận điểm chính thức
