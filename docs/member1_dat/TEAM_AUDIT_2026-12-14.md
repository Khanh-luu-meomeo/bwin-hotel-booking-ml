# Rà soát toàn bộ repo, 14/12/2026 (Member 1, Đạt)

Mục 1 đến 6 là kết quả rà soát lần đầu. Mục 7 ghi những gì đã sửa và kết quả rà soát lại.

Phạm vi: mọi file trên `main` tại commit `fba7a1a`, sheet References_APA7, Task Tracker và sheet đăng ký của lớp. Mỗi con số dưới đây đều được chạy lại từ file trong repo.

## 1. Đối chiếu với đề bài (Track 2)

| Yêu cầu của đề | Trạng thái | Ở đâu / ai |
| --- | --- | --- |
| Một bài toán phân loại, dùng DT, RF hoặc LR | Đạt | LR (Đạt), DT và RF (Khánh); XGBoost đã bỏ |
| Ít nhất 2 mô hình, có baseline | Đạt | Dummy, LR, DT, RF trong Table 3 |
| Dữ liệu thật, nêu nguồn và licence | Đạt (sau sửa) | Section 3 và Table 1 ghi CC BY 4.0 |
| Nói rõ cách chia dữ liệu, có stratify không | Đạt | Section 3: chia theo nhóm, xấp xỉ 80/20, không stratify chính xác |
| Tiền xử lý chỉ fit trên train, ghi rõ trong bài | Đạt | Section 3; CV của cả LR, DT, RF fit lại trong từng fold |
| Xử lý missing, mã hoá, chuẩn hoá | Đạt | Section 3 |
| Tỷ lệ lớp và cách xử lý | Đạt | 37.04% hủy; không cân bằng lại, chọn ngưỡng trên OOF |
| Precision, recall, F1 từng lớp, ROC-AUC | Đạt | Table 3A, 3B |
| Siêu tham số, cách chọn, seed | Đạt | `lr_run_info.json`, `t08_run_info.json`, seed 42 |
| Table 1 dữ liệu | Bản nháp (sau sửa) | `paper_exhibits/table1_dataset.csv`; Châu duyệt |
| Figure 1 sơ đồ pipeline | Bản nháp (sau sửa) | `paper_exhibits/fig1_pipeline_300dpi.png`; Châu duyệt |
| Table 2 các bước tiền xử lý theo thứ tự | Bản nháp (sau sửa) | `paper_exhibits/table2_preprocessing_steps.csv`; Châu duyệt |
| Table 3 mọi chỉ số, mọi mô hình | Đạt (sau sửa dòng LR, mục 7) | Khánh |
| Figure 2 confusion matrix | Có | `fig_t08_confusion_matrices_300dpi.png` |
| Table 4 hệ số hoặc importance kèm diễn giải | Có số liệu; phần diễn giải bằng lời chưa viết | Đạt (OR), Khánh (SHAP) |
| Importance không được đọc như nguyên nhân | Đã giảm rủi ro (mục 7) | Bảng RQ2 nay chỉ so dấu |
| Hình 300 DPI | Đạt | Mọi PNG đều 300 DPI |
| Ít nhất 20 tài liệu, 60% từ 2022 | Đạt, vừa đủ | Mục 5 |
| Abstract 150 đến 200 từ, Intro, Related work | Chưa viết | Đạt (T-12) |
| Results, Discussion, Conclusion | Chưa viết | Khánh (T-14) |
| Ethical statement, AI disclosure, contribution statement | Có bản nháp ethics; AI disclosure và contribution statement chưa có | Châu, Khánh |
| Working title trên sheet lớp | Đã điền | "Predicting Hotel Booking Cancellations Using Machine Learning" |

## 2. Kết quả chung đã kiểm lại

Table 3B (ngưỡng tối ưu F1 chọn trên OOF train, n = 23,785):

| Mô hình | Ngưỡng | ROC-AUC | PR-AUC | F1 lớp hủy | F1 macro | ECE |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy | 0.50 | 0.500 | 0.373 | 0.000 | 0.386 | 0.003 |
| LR | 0.358 | 0.826 | 0.796 | 0.686 | 0.743 | 0.020 |
| DT (depth 12, leaf 25) | 0.371 | 0.831 | 0.785 | 0.696 | 0.748 | 0.018 |
| RF (300 cây, depth 24, leaf 5) | 0.357 | 0.853 | 0.821 | 0.710 | 0.759 | 0.050 |

Kiểm định bổ sung do Đạt chạy (bootstrap ghép cặp, 1,000 lần, seed 42):

- RF hơn LR về ROC-AUC: chênh 0.027, khoảng [0.024, 0.030]. Khác biệt có thật.
- DT hơn LR: chênh khoảng [0.001, 0.008]. Rất nhỏ, không nên viết là DT "tốt hơn rõ".
- RF có ECE 0.050, kém hơn LR (0.020): xác suất của RF kém hiệu chỉnh hơn, cần nói nếu RF được dùng để xếp hạng rủi ro trong PMS.

## 3. Vấn đề cần sửa, theo mức độ

### 3.1 Khánh, T08: dòng LR trong Table 3B lệch với file dự đoán (cần sửa)

`lr_t_f1 = 0.358` được gán cứng, trong khi `lr_predictions.csv` dùng ngưỡng 0.35757. 12 booking đổi nhãn, nên Table 3B ghi LR có 6,365 TP, còn hình confusion matrix của chính T08 ghi 6,371. Recall lớp hủy 0.718 so với 0.719, recall lớp 0 0.777 so với 0.776.

Sửa trong T08 (ô bảng 3) và T09 (ô nạp dữ liệu):

```python
lr_info = json.loads((ROOT / "member1_lr_results" / "lr_run_info.json").read_text())
lr_t_f1 = lr_info["t_F1_exact"]   # 0.3575703..., khớp y_pred trong lr_predictions.csv
lr_t_cost_2to1 = lr_info["t_cost_2to1"]
```

Sau khi sửa, dòng LR khớp hoàn toàn với Table 3 của Đạt và với hình confusion matrix.

### 3.2 Khánh, T09: Figure SHAP panel (a) vẽ sai biến (cần sửa)

`raw_comparison_df` là kết quả của `pd.merge(..., how="outer")`, nên đã bị sắp theo thứ tự chữ cái. `raw_comparison_df.head(10)` vì thế lấy adults, agent, arrival_date..., babies, children, customer_type, deposit_type, và bỏ mất lead_time (hạng 3), market_segment (hạng 5), previous_cancellations (hạng 6). Tiêu đề "Top 10" không đúng với nội dung.

```python
top10_raw = raw_comparison_df.sort_values("Rank_Full").head(10).copy()
```

Cũng nên sắp lại `raw_comparison_df` theo `Rank_Full` trước khi ghi CSV. Legend của panel (a) đang đè lên thanh deposit_type.

### 3.3 Khánh, T09: Figure SHAP panel (b) ghi sai cỡ mẫu

Legend ghi "City Hotel (n = 15,924 test)" và "Resort Hotel (n = 7,861 test)", nhưng SHAP chỉ tính trên mẫu 2,000 booking: 1,351 City và 649 Resort. Thanh "hotel" trong từng phân khúc gần như không có nghĩa, vì trong một phân khúc biến này là hằng số. Nên bỏ "hotel" khỏi panel (b).

### 3.4 Khánh, T09: diễn giải RQ2 và RQ3 cần thận trọng hơn

- Cột `Cross_Model_Agreement` ghi "Strong agreement" cho cả 6 dòng, nhưng không có tiêu chí nào để đo mức "strong". SHAP đo đóng góp vào dự đoán, OR đo liên hệ có điều kiện; hai thứ không cùng thang. Nên đổi thành mô tả trung tính (cùng chiều / khác chiều, thứ hạng), và để phần đánh giá cho người viết Discussion.
- Dòng cuối ghép "previous_bookings_not_canceled & is_repeated_guest" nhưng thứ hạng SHAP chỉ lấy của biến đầu.
- RQ3, phát hiện quan trọng nhất: ở ngưỡng 0.60, 85% booking RF gắn cờ là Non Refund (90% ở ngưỡng 0.70). Độ chính xác gần 100% và FPR gần 0 ở vùng ngưỡng cao đến từ điểm bất thường của deposit_type, không phải từ khả năng nhận biết booking rủi ro. Ngưỡng tối ưu chi phí 2:1 của RF (0.53) nằm trong vùng này. Bài viết phải nói điều này khi đề xuất ngưỡng cho PMS, và nên báo cáo kết quả mô phỏng khi bỏ deposit_type.
- Trên phần booking không phải Non Refund, ROC-AUC còn: RF 0.788, DT 0.755, LR 0.750.
- `simulate_decision_thresholds` vẫn dùng 100 và 15 không có nguồn (đã nêu ngày 13/12).

### 3.5 Khánh, T08: ghi chú nhỏ

- Notebook chạy bằng scikit-learn 1.6.1 trên Colab, notebook LR chạy bằng 1.9.1. Kết quả khớp, nhưng ghi cả hai phiên bản trong phần Method.
- RF được chọn qua 4 cấu hình với 100 cây, rồi fit lại với 300 cây: ghi rõ điều này.
- File `.joblib` không được commit, nên T09 phải fit lại RF (đã kiểm tra khớp xác suất tuyệt đối, tốt).
- Dùng thống nhất một cách viết: "cancelled" (Anh) hay "canceled" (Mỹ). Hiện hai cách viết lẫn nhau giữa các hình.

### 3.6 Châu, Section 3 và báo cáo tiền xử lý

- Câu "information plausibly available at booking creation" và `"prediction_timing": "AT_BOOKING_CREATION"` nói quá: dữ liệu của Antonio là ảnh chụp trạng thái trước ngày đến. Đề xuất: "attributes recorded in the property management system, excluding fields generated after the booking".
- Trích dẫn ghi "António, N. ... (2019)"; sheet dùng "Antonio et al. (2019a)". Thống nhất một cách viết, và thêm hậu tố a/b vì có hai bài Antonio 2019 trong danh sách.
- Tiêu đề Section 3 có dấu gạch dài (—).
- `PREPROCESSING_REPORT.txt` vẫn ghi "PROVISIONAL" và "AWAITING GROUP APPROVAL" cho bốn việc: giữ hay bỏ 180 dòng 0 khách và 1 dòng ADR âm, chấp nhận giữ dòng trùng với chia theo nhóm, danh sách biến, kiểm tra theo thời gian. Cả ba mô hình đã chạy theo phương án giữ nguyên, nên cần ghi quyết định này lại.
- `EDA_REPORT.txt` mục [7] còn ghi "80/20 stratify", khác với cách chia thật.
- Dòng trùng hủy 58.4%, dòng không trùng 26.2%: đây là chi tiết đáng đưa vào Section 3 để giải thích vì sao phải chia theo nhóm.
- Ghi chú "Agent NA ... does NOT assume the booking definitely used or did not use a travel agent" trái với data paper, nơi NULL được định nghĩa là không có agent.
- `arrival_date_year` là một biến đầu vào. Biến này giúp mô hình trên dữ liệu 2015 đến 2017 nhưng không có ý nghĩa cho năm mới khi triển khai. Nên nêu trong phần hạn chế, hoặc thử bỏ biến này.
- Licence của dữ liệu chưa được nêu (đề bắt buộc).

### 3.7 README

README gốc và `docs/README.md` gần như trống. Nên có một bản đồ repo: thứ tự chạy (Member 2 preprocessing, LR, T08, T09), phiên bản thư viện, và file nào cho bảng hoặc hình nào trong bài.

## 4. Task Tracker cần cập nhật

- T-03, T-13: Đạt đã làm xong phần của mình (đã ghi trong `README.md` của Đạt).
- T-06: mô tả vẫn ghi "80/20 stratify" và "is_room_changed", khác với code thật.
- T-09, T-10: đã có kết quả trên repo nhưng tracker vẫn ghi "Not Started".
- T-11: Section 3 đang ở dạng bản nháp, còn thiếu Table 1, Figure 1, Table 2.

## 5. Tài liệu tham khảo (T-13), cập nhật 14/12

Khánh thêm dòng 18 đến 22. Cả năm DOI có trên Crossref.

| Dòng | Kết quả kiểm tra |
| --- | --- |
| 17 Sugiartawan & Wardani (2025) | Vẫn không có trên Crossref: bỏ |
| 18 C-Sánchez & Sánchez-Medina (2024), Engineering Proceedings | Đúng |
| 19 C.-Sánchez et al. (2022), sách Springer | DOI đúng; APA cần thêm tên biên tập viên và tên bộ sách (Smart Innovation, Systems and Technologies) |
| 20 Sánchez-Medina & C-Sánchez (2020), IJHM | Đúng; con số "98%" ở cột tóm tắt cần đối chiếu toàn văn |
| 21 Sánchez et al. (2020), TMP | Đúng theo Crossref (Sánchez, E. C.); cùng một tác giả với "C-Sánchez" ở các dòng khác, nên ghi chú để tránh nhầm khi trích |
| 22 Chen & Guestrin (2016), XGBoost | Đúng, nhưng nhóm không còn dùng XGBoost và cột mô tả ghi sai vai trò: bỏ |

Sau khi bỏ dòng 17 và 22: 20 tài liệu dùng được, 16 tài liệu từ 2022 trở đi (80%). Đạt mức tối thiểu nhưng không có dư; nên thêm 2 đến 3 bài từ mục C trong `REFERENCES_APA7_MEMBER1.md` để có dự phòng. Dòng 10 và 14 vẫn chưa xác nhận được Scopus hoặc WoS.

Nhiều ô tóm tắt trên sheet dùng cách nói chung chung như "cải thiện rõ rệt" hoặc "đạt hiệu quả cao" mà không có số. Ô nào dùng cho bài viết phải được đọc lại từ bài gốc.

## 6. Thay đổi Đạt đã làm trong lần này

- `member1_lr_results/lr_run_info.json` có thêm `t_F1_exact` (0.3575703...). Dùng giá trị này cho ra đúng 0 khác biệt so với `y_pred` trong `lr_predictions.csv`.
- Các kết quả khác của LR không đổi.

## 7. Đã sửa trong lần thứ hai (14/12, tối) và kết quả rà soát lại

Mọi sửa đổi nằm trên nhánh `member1-dat-audit`. Notebook của Khánh được chạy lại bằng đúng phiên bản Khánh đã dùng (scikit-learn 1.6.1, shap 0.54.1) để kết quả không bị lệch.

| Mục | Đã làm | Kiểm tra lại |
| --- | --- | --- |
| 3.1 T08 Table 3B | Đọc `t_F1_exact` từ `lr_run_info.json`; thêm assert so với `lr_predictions.csv` | `dt_predictions.csv`, `rf_predictions.csv` và mọi bảng khác trùng từng byte với bản cũ; chỉ dòng LR trong Table 3B đổi, nay TP/FP/FN/TN = 6,371 / 3,337 / 2,489 / 11,588, khớp hình confusion matrix và bảng của Đạt |
| 3.2 T09 Figure SHAP (a) | Sắp `raw_comparison_df` theo `Rank_Full` | Hình hiện đúng 10 thuộc tính hạng 1 đến 10; legend không còn đè thanh |
| 3.3 T09 Figure SHAP (b) | Legend lấy cỡ mẫu thật (1,351 City, 649 Resort); bỏ thanh "hotel" | Đã xem lại hình |
| 3.4 T09 cột "Strong agreement" | Thay bằng so sánh dấu: dấu SHAP (tương quan giá trị và SHAP) và dấu OR, cột `Same_Sign`; mỗi mức của biến phân loại một dòng; is_repeated_guest có thứ hạng riêng | Cả 9 dòng cùng dấu. Lưu ý: OR của Transient-Party khi có deposit_type là 0.57 [0.29, 1.13], khoảng tin cậy chứa 1 |
| 3.4 T09 PMS | Thêm cột `Non_Refund_Share_of_Flagged_%`; ngưỡng của RF và LR đọc từ file, không gán cứng | RF ở ngưỡng 0.60: 85.0% booking bị gắn cờ là Non Refund; 0.70: 90.5%; 0.80: 94.6% |
| 3.5 T08 và T09 trên máy khác Colab | Ô tải zip của Colab chỉ chạy khi có `google.colab` | Cả hai notebook chạy hết, 0 lỗi |
| Giá trị SHAP | Không đổi | Trùng tuyệt đối với bản của Khánh (chênh lệch lớn nhất 0.0) |
| Thư mục T09 | `T09_outputs_for_github/member3_t09_shap_pms_results/` chuyển về `member3_t09_shap_pms_results/`, đúng nơi notebook ghi ra | |
| 3.6 Section 3 | Thêm nguồn, licence, giai đoạn dữ liệu; sửa câu "available at booking creation"; tỷ lệ hủy của dòng trùng; agent thiếu là "không có agent"; mô tả CV fit lại trong fold; hạn chế của arrival year; quyết định giữ dòng bất thường; sửa trích dẫn thành Antonio et al. (2019a); bỏ dấu gạch dài | Đọc lại toàn bộ bản nháp |
| Bảng và hình bắt buộc còn thiếu | `paper_exhibits/make_exhibits.py` sinh Table 1, Table 2 và Figure 1 (300 DPI) từ file của Member 2 | Mọi con số đọc từ file, không gõ tay; Châu cần duyệt nội dung |
| 3.7 README | README gốc có thứ tự chạy, phiên bản thư viện, nguồn của từng bảng và hình | Mọi đường dẫn trong README đều tồn tại |
| Tracker | T-03: Done; T-13: In Progress kèm ghi chú | |
| Trang HTML ngày 9/12 | Cập nhật kết quả cuối, RQ hiện hành, mục A.2; đánh dấu mục E là bản nháp cũ | |

Chưa sửa vì cần cả nhóm quyết định: thay hoặc bỏ dòng 17 và 22 trong References; giả định 100 và 15 trong `simulate_decision_thresholds`; có dùng phân tích loại bỏ các dòng bất thường hay không; ai duyệt Table 1, Table 2 và Figure 1.
