# Member 1 (Đạt): Hướng dẫn dùng ngay (bản tiếng Việt)

Bản này tóm tắt toàn bộ phần của Đạt để cả nhóm dùng ngay. Các file tiếng Anh trong cùng thư mục là bản gốc để đưa vào paper; khi hai bản khác nhau, lấy bản tiếng Anh.

## 1. File nào ở đâu

| Nội dung | File |
| --- | --- |
| Notebook Logistic Regression (T-07) | `notebooks/02_(DAT)_logistic_regression.ipynb` |
| Bảng, hình 300 DPI, kết quả | `member1_lr_results/` |
| File dự đoán chung cho Khánh | `outputs/predictions/lr_predictions.csv` |
| Câu hỏi nghiên cứu (T-03) | `RESEARCH_QUESTIONS.md` |
| Bảng tổng quan tài liệu (T-01) | `LITERATURE_REVIEW_TABLE.md` |
| Danh sách trích dẫn và kết quả rà soát (T-13) | `REFERENCES_APA7_MEMBER1.md` |
| Dàn ý Introduction, Related work, Abstract (T-12) | `T12_WRITING_OUTLINE.md` |
| Các vấn đề phương pháp cả nhóm cần quyết | `METHOD_NOTES_FOR_TEAM.md` |
| Nhận xét về khung đánh giá T-05 của Khánh | `REVIEW_OF_M3_T05.md` |
| Rà soát toàn bộ repo của cả nhóm, đối chiếu đề, và các sửa đổi (14/12) | `TEAM_AUDIT_2026-12-14.md` |
| Rà soát lần ba trên `main` (16/12): kiểm tra độc lập, ảnh hưởng của dòng trùng | `TEAM_AUDIT_2026-12-16.md` |
| Quyết định nhóm đã đối chiếu và checklist yêu cầu Track 2 (16/12) | `TEAM_DECISIONS_AND_BRIEF_CHECKLIST.md` |
| Phân tích bổ sung theo kiến thức đã học (overfitting, cây depth 3, tuyến tính lead_time, bootstrap, độ nhạy PMS) | `supplementary/README.md` |

## 2. Trạng thái công việc

| Task | Đã xong | Còn lại |
| --- | --- | --- |
| T-03 | 3 câu hỏi nghiên cứu; RQ1 gồm LR và RF (DT là mô hình đối chiếu), đúng danh sách phương pháp của Track 2 | Châu và Khánh duyệt |
| T-07 | Notebook chạy hết trên split của Châu; đã xuất odds ratio, y_pred, y_prob; đã khớp với T-05 | Đạt tự chạy lại trên máy và tự viết phần diễn giải |
| T-01 (dòng 2 đến 8) | Đã điền sheet; 7 DOI đã kiểm trên Crossref | Đọc toàn văn các bài đánh dấu ABS hoặc SEC |
| T-13 | Đã kiểm dòng 1 đến 22 trên Crossref; sửa dòng 9 và 16; dòng 17 không có DOI trên Crossref; dòng 22 không còn cần | Bỏ dòng 17 và 22: còn đúng 20 bài, 80% từ 2022; nên thêm 2 đến 3 bài dự phòng |
| T-12 | Dàn ý có nguồn cho từng đoạn | Đạt tự viết; Abstract chờ bảng so sánh của Khánh |

## 3. Chạy notebook

1. Cài Python 3.10 trở lên cùng `numpy pandas scipy scikit-learn statsmodels matplotlib joblib jupyter`.
2. Mở notebook từ thư mục gốc của repo hoặc từ `notebooks/`. Notebook tự tìm `member2_preprocessing_results/`.
3. Run All, khoảng 8 phút. Bản đã commit dùng scikit-learn 1.9.1 và statsmodels 0.15.0; ghi lại phiên bản của máy mình khi chạy.

## 4. Thiết kế mô hình

- Dữ liệu: 95,605 dòng train, 23,785 dòng test, 388 cột sau mã hoá, seed 42.
- Baseline: Dummy dự đoán lớp đa số.
- Cross-validation: StratifiedGroupKFold 5 fold trên tập train; mỗi nhóm là các dòng có cùng hồ sơ đặc trưng (32,507 dòng train lặp lại hồ sơ của một dòng trước đó). Bước điền thiếu, chuẩn hoá và mã hoá được fit lại bên trong từng fold.
- Lưới tham số: C thuộc {0.01, 0.1, 1, 10}, L1 hoặc L2, class_weight None hoặc balanced, solver liblinear.
- Quy tắc chọn: ROC-AUC CV cao nhất; trong các cấu hình cách tốt nhất không quá 0.001, ưu tiên class_weight=None vì cân bằng lại lớp làm lệch xác suất (van den Goorbergh et al., 2022).
- Mô hình chọn: C = 0.1, L2, class_weight = None; ROC-AUC CV 0.831 (SD 0.006).
- Ngưỡng chọn trên dự đoán out-of-fold của tập train, không dùng tập test: tối ưu F1 là 0.358; tối ưu chi phí với C_FP:C_FN = 2:1 là 0.61.

## 5. Kết quả trên tập test (23,785 booking)

| Mô hình và ngưỡng | Precision (hủy) | Recall (hủy) | F1 (hủy) | Specificity | ROC-AUC | PR-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| Dummy | 0.000 | 0.000 | 0.000 | 1.000 | 0.500 | 0.373 |
| LR, ngưỡng 0.50 | 0.848 | 0.484 | 0.616 | 0.949 | 0.826 | 0.796 |
| LR, ngưỡng 0.358 | 0.656 | 0.719 | 0.686 | 0.776 | 0.826 | 0.796 |
| LR, ngưỡng 0.61 (chi phí 2:1) | 0.957 | 0.388 | 0.552 | 0.990 | 0.826 | 0.796 |

Theo từng lớp ở ngưỡng 0.358: không hủy P 0.823, R 0.776, F1 0.799; hủy P 0.656, R 0.719, F1 0.686; macro F1 0.743.

Khoảng tin cậy bootstrap 95% (2,000 lần): ROC-AUC 0.826 [0.821, 0.832]; F1 lớp hủy 0.686 [0.679, 0.694].

| Kiểm tra độ vững | ROC-AUC |
| --- | --- |
| Mô hình chính | 0.826 |
| Chia theo thời gian, test năm 2017 | 0.797 |
| Bỏ deposit_type | 0.805 (chênh -0.021 [-0.024, -0.018]) |
| Gộp agent dưới 50 booking | 0.826 |
| Chỉ City Hotel | 0.831 |
| Chỉ Resort Hotel | 0.799 |

Hiệu chỉnh xác suất: class_weight=None có Brier 0.152, ECE 0.020; balanced có Brier 0.159, ECE 0.082.

Table 4 (`member1_lr_results/table4_odds_ratios_with_without_deposit.csv`): mỗi mô hình (có và không có deposit_type) có cột OR, CI 95% và p-value riêng. Khi bỏ deposit_type, OR của Groups so với Direct tăng từ 1.78 lên 10.72 vì 63% booking Non Refund thuộc Groups. Không đọc OR 363 của Non Refund như một tác động.

## 6. Ba câu hỏi nghiên cứu (bản dịch, bản chính ở `RESEARCH_QUESTIONS.md`)

- RQ1 Hiệu năng: Với các thuộc tính booking ghi trong PMS, sau khi loại các biến phát sinh sau khi đặt, Logistic Regression và Random Forest dự đoán hủy phòng chính xác đến đâu, và khoảng cách giữa hai mô hình lớn bao nhiêu?
- RQ2 Yếu tố: Đặc điểm booking nào gắn chặt nhất với việc hủy, và odds ratio của LR có thống nhất với SHAP của Random Forest không?
- RQ3 Ứng dụng PMS: Nên đặt ngưỡng xác suất để gắn cờ booking rủi ro cao thế nào, khi chi phí của overbooking và của một lần hủy không lường trước khác nhau?

Luôn viết "gắn với" (associated with), không viết "gây ra", cho odds ratio và SHAP.

## 7. Việc cả nhóm còn phải quyết (cập nhật 16/12)

Đã xong: thay XGBoost bằng Decision Tree; Table 3 có chỉ số cả hai lớp; ngưỡng mọi mô hình chọn trên out-of-fold train; báo cáo kết quả khi bỏ deposit_type cho cả ba mô hình; sửa tracker T-06; điền Working title.

Còn mở:

1. **Xác nhận track và đề tài** trước 23:59 ngày 20/12 (Châu, người liên hệ).
2. **LR có spline cho lead_time:** CV ROC-AUC 0.832 lên 0.838 (`supplementary/s3`). Dùng làm mô hình chính hay chỉ báo cáo như kiểm tra bổ sung.
3. **Tỷ lệ chi phí C_FP:C_FN** cho RQ3 và giả định giá trị/chi phí của mô phỏng PMS (`supplementary/s5`) cần nhóm thống nhất và giải thích.
4. **Dòng trùng trong tập test** làm chỉ số cao hơn khoảng 0.07 ROC-AUC (`checks/`): cần một câu trong Results hoặc Discussion.
5. **Kiểm tra theo thời gian** dùng siêu tham số và ngưỡng chọn trên dữ liệu train có cả năm 2017: ghi là hạn chế.
6. **Châu duyệt Table 1, Table 2, Figure 1** trong `paper_exhibits/`.

## 8. Nhận xét T-05 của Khánh (chi tiết ở `REVIEW_OF_M3_T05.md`)

- Chạy tốt với file của Đạt: khớp 23,785 dòng; ROC-AUC CV của LR qua T-05 là 0.8308, trùng kết quả của Đạt.
- Đã xử lý trong T08 và T09: ngưỡng đúng, chỉ số cả hai lớp, ngưỡng chọn trên out-of-fold. Giả định 100 và 15 của mô phỏng PMS được kiểm tra độ nhạy trong `supplementary/s5`.
- Khi gọi cho LR: dùng `t_F1_exact` trong `member1_lr_results/lr_run_info.json` (0.35757...), không gán cứng 0.358.

## 9. Trích dẫn (T-13), trạng thái 16/12

- 22 bài được giữ, 18 bài từ 2022 trở đi (81.8%); mọi DOI có trên Crossref. Ô đếm trên sheet bỏ qua dòng ghi "Loại".
- Dòng 17 (không có trên Crossref) và 22 (XGBoost, không dùng) ghi "Loại".
- Dòng 23 và 24 là hai bài phương pháp: Kapoor & Narayanan (2023) về rò rỉ dữ liệu, van den Goorbergh et al. (2022) về cân bằng lớp.
- Dòng 10 và 14: chưa xác nhận được Scopus hoặc WoS.
- Bài nào được trích trong paper thì phải đọc toàn văn; bài nào có trong danh sách thì phải được trích.

## 10. Quy định AI và việc Đạt tự làm

Đề cho dùng AI để sửa ngôn ngữ, gỡ lỗi code và tìm tài liệu; không cho AI tạo phần phân tích và diễn giải. Vì vậy:

- Đạt chạy lại notebook, hiểu từng bước và tự viết phần diễn giải kết quả.
- Introduction, Related work và Abstract do Đạt tự viết theo `T12_WRITING_OUTLINE.md`; Claude chỉ sửa câu chữ và đối chiếu số liệu.
- Ghi chú AI disclosure phải nêu đúng: Claude được dùng để tìm và kiểm tra tài liệu (DOI trên Crossref), soạn và gỡ lỗi code notebook, kiểm tra code chạy được, và soạn các tài liệu làm việc trong thư mục này.
