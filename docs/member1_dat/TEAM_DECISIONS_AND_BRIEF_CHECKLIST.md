# Quyết định của nhóm và đối chiếu với yêu cầu của giảng viên (16/12/2026)

Tài liệu này ghép 6 quyết định nhóm đã chốt với kết quả kiểm tra trên repo. Mỗi quyết định có: bằng chứng trên repo, điều phải viết đúng trong bài, và việc còn lại. Phần cuối đối chiếu từng yêu cầu của đề bài Track 2 với file trên repo.

Quy định GenAI của đề bài: AI không được viết "the analysis and its interpretation". Tài liệu này chỉ ghi số liệu đã kiểm, vị trí file và các điểm bắt buộc phải có. Câu chữ diễn giải trong bài do nhóm tự viết.

## 1. Sáu quyết định của nhóm, đã đối chiếu

| # | Quyết định nhóm | Kết quả đối chiếu | Bằng chứng trên repo | Cách viết đúng trong bài |
| --- | --- | --- | --- | --- |
| 1 | Prediction timing: At Booking Creation | Giữ làm thời điểm ra quyết định dự kiến. Dữ liệu lưu trạng thái booking ngay trước ngày đến (Antonio et al., 2019a), nên không chứng minh được mọi biến có sẵn tại lúc đặt. Danh sách 23 biến loại mọi biến sinh ra sau khi đặt để xấp xỉ thời điểm này | `run_summary.json`: `prediction_timing = AT_BOOKING_CREATION` và `prediction_timing_note`; `feature_policy.csv` | Viết "the intended prediction point is booking creation"; kèm một câu hạn chế: các giá trị là bản ghi trước ngày đến nên chỉ xấp xỉ thông tin lúc đặt. Không viết "all features are available at booking creation" |
| 2 | Giữ 31,994 dòng trùng, chia theo nhóm (group-aware split) | Đúng: 0 hồ sơ đầu vào dùng chung giữa train và test. Đã kiểm độ nhạy (s8): bỏ dòng trùng khỏi train làm ROC-AUC trên test đầy đủ đổi −0.010 (LR), −0.005 (DT), −0.010 (RF); trên test không trùng đổi −0.002, +0.000, −0.002. Thứ hạng RF > DT ≈ LR không đổi | `supplementary/results/s8_anomaly_duplicate_sensitivity.csv`; `checks/test_duplicate_sensitivity.csv` | Nêu số dòng trùng, lý do giữ (không có mã booking), cách chia theo nhóm, và kết quả độ nhạy. Ghi rằng 43% dòng test thuộc nhóm trùng và điểm trên test không trùng thấp hơn (ROC-AUC LR 0.761, DT 0.767, RF 0.788) |
| 3 | Tạm giữ 180 dòng zero-guest và 1 dòng ADR âm, ghi là hạn chế; kiểm độ nhạy nếu cần | Đã kiểm (s8): bỏ 181 dòng này khỏi train và test làm ROC-AUC đổi tối đa 0.0003. Quyết định giữ không ảnh hưởng kết quả | `s8_anomaly_duplicate_sensitivity.csv` (biến thể A) | Không cần ghi "will be tested later" nữa: ghi là đã kiểm và kết quả không đổi. Câu cuối đoạn 3 của `docs/SECTION3_DATA_METHODOLOGY_DRAFT.md` ("a sensitivity analysis that excludes them remains future work") cần Châu sửa theo s8 |
| 4 | 23 biến đầu vào, loại biến có nguy cơ rò rỉ | Đúng. Loại vì là kết quả hoặc xảy ra sau khi đặt: reservation_status, reservation_status_date, assigned_room_type, booking_changes, days_in_waiting_list, total_of_special_requests. Tạm loại vì chưa xác minh được thời điểm: country, adr, required_car_parking_spaces. Loại vì thiếu 94%: company. Không tạo is_room_changed | `feature_policy.csv`; Table 2 trong `paper_exhibits/` | Liệt kê đủ nhóm biến bị loại và lý do (Table 2 hoặc một câu trong mục 3) |
| 5 | Train/Test 80.08% / 19.92%, preprocessing chỉ fit trên train | Đúng: 95,605 / 23,785 dòng. Preprocessing fit trên train, và trong CV được fit lại trong từng fold (Pipeline). Split chọn trong nhiều lần GroupShuffleSplit lần có tỉ lệ gần 20% và tỉ lệ huỷ gần nhất, nên gần phân tầng nhưng không phải `stratify=y` chính xác: tỉ lệ huỷ train 36.99%, test 37.25% | `run_summary.json`; `BWIN_MEM2_02_Preprocessing.py` (hàm `grouped_near_stratified_split`) | Đề bài bắt buộc nói split có stratified không: viết "group-aware, approximately stratified" kèm hai tỉ lệ huỷ. Viết rõ câu "all preprocessing was fitted on the training data only" (mục checklist của đề) |
| 6 | Đạt và Khánh dùng cùng bộ dữ liệu; Đạt dùng regularization và thận trọng với hệ số biến tổng và biến thành phần | Đúng: cả ba mô hình dùng cùng file của Châu, cùng 23,785 dòng test. LR dùng L2, C = 0.1. Kiểm tra s9: total_nights bằng đúng tổng hai biến số đêm (100% dòng) và total_guests bằng tổng ba biến số khách (99.997%), nên hệ số riêng lẻ của 7 biến này trong LR sklearn không xác định được. Ví dụ: hệ số riêng của total_guests âm (−0.027 theo SD) nhưng thêm một người lớn thực tế làm odds tăng (OR 1.097 mỗi người) | `supplementary/results/s9_total_component_effects.csv`; `member1_lr_results/table4_odds_ratios_with_without_deposit.csv` | Khi diễn giải chỉ dùng: (a) mô hình statsmodels trong Table 4 (chỉ có total_nights, OR 1.050 [1.029; 1.072] mỗi đêm), hoặc (b) hiệu ứng gộp trong s9. Không diễn giải riêng hệ số sklearn của total_* và biến thành phần |

## 2. Yêu cầu Track 2 của đề bài và trạng thái

Trọng số chấm bài viết Track 2: Problem and dataset 15%; Literature 10%; Pipeline correctness 25%; Evaluation 20%; Interpretation 10%; Required figures and tables 10%; Writing, format, APA 10%.

### 2.1 Bảng và hình bắt buộc

| Mục đề bài | Nội dung yêu cầu | File trên repo | Trạng thái | Người làm |
| --- | --- | --- | --- | --- |
| Table 1 | Nguồn, số dòng, số biến, biến mục tiêu, tỉ lệ lớp | `paper_exhibits/table1_dataset.csv` | Bản nháp, chờ Châu duyệt | Châu |
| Figure 1 | Pipeline từ dữ liệu gốc đến đánh giá | `paper_exhibits/fig1_pipeline_300dpi.png` | Bản nháp, chờ Châu duyệt | Châu |
| Table 2 | Các bước tiền xử lý theo thứ tự | `paper_exhibits/table2_preprocessing_steps.csv` | Bản nháp, chờ Châu duyệt | Châu |
| Table 3 | Mọi chỉ số của mọi mô hình trong một bảng | `member3_rf_dt_results/table3_comparison_threshold_tF1.csv` | Có, đủ hai lớp và baseline | Khánh |
| Figure 2 | Confusion matrix | `member3_rf_dt_results/figures/fig_t08_confusion_matrices_300dpi.png` | Có | Khánh |
| Table 4 | Hệ số hoặc độ quan trọng, kèm lời đọc của nhóm | `member1_lr_results/table4_odds_ratios_with_without_deposit.csv`, `member3_t09_shap_pms_results/t09_rq2_lr_or_vs_rf_shap_comparison.csv` | Số liệu có; lời đọc nhóm tự viết | Đạt, Khánh |

### 2.2 Phương pháp phải báo cáo đầy đủ

| Yêu cầu đề bài | Số liệu để đưa vào bài | Nguồn |
| --- | --- | --- |
| Cách chia dữ liệu, tỉ lệ, có stratified không | 95,605 / 23,785 (80.08% / 19.92%); group-aware, gần phân tầng; CV 5 fold StratifiedGroupKFold | `run_summary.json` |
| Preprocessing chỉ fit trên train | Có; trong CV fit lại trong từng fold | `T05_evaluation_framework.py`, notebook LR |
| Missing values, mã hoá, chuẩn hoá | Số: trung vị + StandardScaler; phân loại: `__MISSING__` + one-hot; agent thiếu = không qua đại lý | Table 2 |
| Tỉ lệ lớp và cách xử lý | Huỷ 37.0%; không resampling; class_weight thử trong CV của LR (chọn None); ngưỡng chọn trên dự đoán out-of-fold | `lr_run_info.json`, `t08_run_info.json` |
| Precision, recall, F1 từng lớp, ROC-AUC | Có cho cả ba mô hình và Dummy | Table 3 |
| Hyperparameter và cách chọn | LR: C = 0.1, L2, liblinear. DT: depth 12, leaf 25. RF: 300 cây, depth 24, leaf 5, sqrt. Chọn bằng grid search, grouped 5-fold CV, theo ROC-AUC. Riêng LR: trong các cấu hình cách ROC-AUC cao nhất không quá 0.001, ưu tiên không dùng class weight (để xác suất không bị lệch), rồi đến C lớn nhất; cấu hình balanced cao hơn 0.0002 nhưng không được chọn vì lý do này | `cv_grid_results.csv`, `dt_cv_grid_results.csv`, `rf_cv_grid_results.csv` |
| Random seed | 42 | mọi script |
| Nguồn, giấy phép, ẩn danh | Antonio et al. (2019a), Data in Brief; CC BY 4.0; dữ liệu đã ẩn danh, không có trường định danh | `LITERATURE_REVIEW_TABLE.md` dòng 1 |
| Baseline | Dummy đa số: ROC-AUC 0.5, PR-AUC 0.373; LR cũng là baseline đơn giản theo đề | Table 3 |

### 2.3 Lỗi bị trừ điểm và cách repo tránh

| Lỗi đề bài nêu | Trạng thái |
| --- | --- |
| Chỉ báo cáo accuracy | Tránh: báo recall từng lớp, ROC-AUC, PR-AUC |
| Không có baseline | Tránh: Dummy và LR |
| Rò rỉ dữ liệu | Tránh: split theo nhóm, preprocessing trong fold, loại biến sau khi đặt |
| Đọc độ quan trọng như nguyên nhân | Phải tránh khi viết: dùng "associated with", không dùng "drives" hay "causes" |

### 2.4 Hình thức bài và video

| Yêu cầu | Chi tiết | Trạng thái |
| --- | --- | --- |
| Độ dài | 6–8 trang gồm hình và bảng | Chưa viết |
| Ngân sách trang | Introduction 0.75; Related work 1.25; Data and method 2; Results and discussion 2.25; Conclusion and limitations 0.5 | Theo dàn ý T-12 |
| Định dạng | A4, lề 2.5 cm, một cột, 11 pt, giãn dòng 1.15, heading đánh số tối đa 3 cấp | Chưa làm |
| Front matter | Tiêu đề, tên và mã số sinh viên, số nhóm 33, abstract 150–200 từ nêu kết quả có số, 4–6 keywords | Chưa làm |
| Hình | ≥ 300 DPI; chú thích hình ở dưới, bảng ở trên; mỗi hình và bảng được nhắc trong bài | Mọi PNG trên repo đều 300 DPI |
| Tài liệu tham khảo | ≥ 20; ≥ 60% từ 2022; APA 7; DOI dạng https://doi.org/...; kiểm Crossref; trích dẫn nào cũng có trong danh sách và ngược lại | Sheet References_APA7: 22 mục còn giữ, 18 từ 2022 (81.8%). Đạt yêu cầu. Đã kiểm 16/12: Rahmawati & Nurohim (2025) và Baroah & Hakim (2024) đăng ở tạp chí quốc gia Indonesia (SINTA), không thuộc Scopus/WoS; đã ghi cảnh báo trong sheet. Bỏ hai bài thì còn 20 mục, 16 từ 2022 (80%). Ba bài thay thế đã kiểm chỉ mục nằm ở mục E của `REFERENCES_APA7_MEMBER1.md`. Nếu bài trích Random Forest thì thêm Breiman (2001), DOI 10.1023/A:1010933404324 (tài liệu nền tảng, đã kiểm Crossref) |
| Sau phần chính | Acknowledgements → Ethical Statement → AI disclosure → References; contribution statement là bảng ở cuối | Chưa làm |
| File | `BWIN_Team33_Paper.docx` và `.pdf` | Chưa làm |
| Similarity | Dưới 20% (không tính tham khảo và trích dẫn) | Kiểm trước khi nộp |
| Video | 13–16 phút; mọi thành viên nói gần bằng nhau; YouTube unlisted; tên `BWIN_Team33_Video`; mọi hình và bảng trong video phải có trong bài | Chưa làm |
| Hạn | Xác nhận track và đề tài: 20/12/2026 23:59. Nộp bài và video: 18/01/2027 23:59 | |

## 3. Việc còn lại theo thứ tự

1. Châu xác nhận track và đề tài trước 20/12/2026 23:59.
2. Cả nhóm chốt: dùng spline cho lead_time trong LR hay không (s3); tỉ lệ chi phí C_FP:C_FN cho RQ3. Nếu dùng spline, chạy lại notebook LR, T08 và T09 trước khi viết Results.
3. Châu duyệt Table 1, Table 2, Figure 1; hoàn thiện Section 3 với các câu bắt buộc ở mục 1 và 2.2.
4. Nhóm quyết định giữ hay thay hai bài Rahmawati và Baroah (không thuộc Scopus/WoS); nếu thay, đọc các bài ở mục E của `REFERENCES_APA7_MEMBER1.md` trước khi trích. Thống nhất cách viết tên tác giả C-Sánchez.
5. Mỗi người tự viết phần của mình: Đạt (Introduction, Related work, Abstract), Châu (Data and method), Khánh và Đạt (Results and discussion, Table 4 và lời đọc), cả nhóm (Conclusion and limitations).
6. Ethical statement, AI disclosure, contribution statement, định dạng, đặt tên file.
7. Video 15 phút theo khung của đề: 0–2 vấn đề; 2–4 nghiên cứu trước và khoảng trống; 4–8 phương pháp; 8–13 kết quả; 13–15 ý nghĩa, hạn chế, hướng tiếp.

## 4. File khung bài viết

`paper/BWIN_Team33_Paper_TEMPLATE.docx` (tạo bằng `node paper/build.js`) đã đúng định dạng đề bài và có sẵn Table 1–4, Figure 1–2, danh sách tham khảo APA 7 và bảng đóng góp theo Task Tracker. Ô vàng là ghi chú các ý và số liệu bắt buộc; chữ đỏ là chỗ nhóm tự viết. Xoá mọi ô vàng trước khi nộp. Khi đổi tên thành `BWIN_Team33_Paper.docx`, xuất thêm PDF và kiểm PDF khớp với Word.
