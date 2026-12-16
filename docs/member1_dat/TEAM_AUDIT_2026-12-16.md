# Rà soát lần ba, 16/12/2026 (Member 1, Đạt)

Phạm vi: `main` tại commit `5914501` (sau khi PR #3 và #4 được merge), sheet References_APA7 và Task Tracker. Mọi kiểm tra chạy trên một bản clone sạch từ GitHub, không dùng file trung gian của lần trước.

## 1. Kiểm tra độc lập: kết quả

| Kiểm tra | Kết quả |
| --- | --- |
| Table 3 (cả ba mô hình) tính lại từ `outputs/predictions/*.csv` bằng scikit-learn | Khớp mọi ô: TP, FP, FN, TN, precision, recall, F1 theo từng lớp, ROC-AUC, PR-AUC, Brier |
| Thứ tự dòng và nhãn của ba file dự đoán | Khớp `y_test.csv` và `test_row_id` 0 đến 23,784 |
| Biến cấm trong đầu vào (adr, special requests, parking, country, booking_changes, is_room_changed, reservation_status, assigned_room_type, company) | Không có |
| Hồ sơ đầu vào xuất hiện ở cả train và test | 0 |
| `paper_exhibits/make_exhibits.py` chạy lại | Sinh ra file giống hệt từng byte |
| Ba notebook (LR, T08, T09) | Mọi ô đã chạy, 0 lỗi |
| 14 hình PNG trong repo | Đều 300 DPI |
| Đường dẫn trong README | Đều tồn tại |
| Dấu gạch dài và từ ngữ kiểu AI trong file văn bản | Không còn, trừ một dấu gạch trích nguyên văn trong báo cáo 14/12. Đã sửa "publication-grade" trong T05 và chữ "drivers" mang nghĩa nhân quả trong T09 |

## 2. Phát hiện mới: dòng trùng trong tập test làm chỉ số cao hơn thực tế

Cách chia theo nhóm bảo đảm không có hồ sơ nào nằm ở cả train và test. Nhưng bên trong tập test vẫn có nhiều booking trùng hồ sơ với nhau:

- 10,224 trên 23,785 dòng test (43.0%) thuộc một nhóm trùng; chỉ có 15,775 hồ sơ khác nhau. Nhóm lớn nhất có 150 dòng, và 5,170 dòng thuộc các nhóm từ 10 dòng trở lên.
- Dòng trùng có tỷ lệ hủy 49.4%, dòng không trùng 28.1%. Trong dòng trùng, 35.9% là Groups, 26.6% là Non Refund (so với 0.4% ở dòng không trùng). 98.2% booking Non Refund trong tập test nằm trong nhóm trùng.
- 213 trên 2,214 hồ sơ trùng có cả nhãn hủy và không hủy.

Chỉ số khi mỗi hồ sơ chỉ tính một lần (`checks/test_duplicate_sensitivity.csv`):

| Mô hình | ROC-AUC, mọi dòng | ROC-AUC, mỗi hồ sơ một dòng | Như trên, bỏ Non Refund | F1 lớp hủy, mọi dòng | F1 lớp hủy, mỗi hồ sơ một dòng |
| --- | --- | --- | --- | --- | --- |
| LR | 0.826 | 0.758 | 0.749 | 0.686 | 0.574 |
| DT | 0.831 | 0.764 | 0.755 | 0.696 | 0.586 |
| RF | 0.853 | 0.782 | 0.774 | 0.710 | 0.601 |

Đọc bảng này:

- Thứ tự LR < DT < RF không đổi, và RF vẫn hơn LR khoảng 0.024.
- Mức tuyệt đối giảm khoảng 0.07 ROC-AUC. Kết quả trên mọi dòng phần lớn đến từ các booking đoàn lặp lại và nhóm Non Refund, là những trường hợp dễ đoán.
- Tỷ lệ hủy trên tập rút gọn là 29.5%, nên PR-AUC cần so với mốc 0.295 chứ không phải 0.373.
- Ngưỡng đang dùng được chọn trên dữ liệu có dòng trùng, nên F1 ở bảng trên chưa phải mức tốt nhất cho tập rút gọn.

Đề nghị cho bài viết: báo cáo Table 3 như hiện tại, kèm một dòng hoặc một câu về kết quả khi mỗi hồ sơ chỉ tính một lần. Section 3 đã giải thích vì sao giữ dòng trùng; phần Results và Discussion cần nói rằng giữ dòng trùng làm chỉ số trên tập test cao hơn. Đây là quyết định của nhóm, chưa có trong paper.

## 3. Đối chiếu lại với đề (trạng thái 16/12)

| Hạng mục | Trạng thái |
| --- | --- |
| Phân tích: mô hình, baseline, chỉ số theo lớp, seed, chống rò rỉ, Table 1 đến 4, Figure 1 và 2 | Đủ trên repo. Table 1, Table 2, Figure 1 đang chờ Châu duyệt |
| Kiểm tra độ vững: theo thời gian, bỏ deposit_type, theo khách sạn, theo dòng trùng | Đủ |
| Tài liệu tham khảo | Đã xong (mục 6): 22 bài được giữ, 18 bài từ 2022 (81.8%), mọi DOI có trên Crossref |
| Bài viết: Abstract, Introduction, Related work, Results, Discussion, Conclusion | Chưa có trên repo |
| Ethical statement | Có bản nháp trong Section 3 |
| AI disclosure, contribution statement | Chưa có |
| Video 13 đến 16 phút | Chưa bắt đầu |
| Xác nhận track và đề tài (hạn 20/12/2026, 23:59) | Không có dấu vết trên repo hay tracker. Châu (người liên hệ) cần xác nhận |

## 4. Task Tracker chưa khớp với repo

- T-09 (SHAP) và T-10 (hình EDA) đã có kết quả trên repo nhưng vẫn ghi "Not Started".
- T-11 đã có bản nháp Section 3, Table 1, Table 2, Figure 1 nhưng vẫn ghi "Not Started".
- T-06 vẫn mô tả "80/20 stratify" và "is_room_changed", khác với code.

Đây là ô của Châu và Khánh nên Đạt không tự sửa.

## 5. Còn lại từ lần trước, chưa ai quyết

- Bỏ dòng 17 và 22 trong References, thêm 2 đến 3 bài dự phòng.
- Thay giả định doanh thu 100 và chi phí 15 trong `simulate_decision_thresholds`, hoặc ghi rõ là giả định.
- `member2_eda_results/EDA_REPORT.txt` mục [7] còn ghi "80/20 stratify"; `PREPROCESSING_REPORT.txt` còn ghi "PROVISIONAL". Hai file này do script của Châu sinh ra, nên cần sửa trong script rồi chạy lại.
- AI disclosure phải ghi đúng phần việc AI đã làm: code của notebook LR, các bản sửa T08 và T09, Table 1, Table 2, Figure 1, phần sửa Section 3 và các báo cáo rà soát.

## 6. Hoàn thiện thêm ngày 16/12 (sau lần rà soát)

| Việc | Kết quả |
| --- | --- |
| References | Dòng 17 và 22 đánh dấu "Loại" (giữ lại để có lịch sử). Thêm dòng 23 Kapoor & Narayanan (2023) và dòng 24 van den Goorbergh et al. (2022), đều đã kiểm trên Crossref; hai bài này là căn cứ cho cách chia dữ liệu và việc không cân bằng lại lớp. Công thức đếm sửa thành đếm dòng 6 đến 60 và bỏ qua dòng "Loại": 18/22 = 81.8% |
| Task Tracker | T-06 mô tả lại đúng với code (chia theo nhóm, 23 biến, không dùng is_room_changed); T-09, T-10 Done; T-11 In Progress; T-13 Done |
| Báo cáo của Member 2 | `PREPROCESSING_REPORT.txt` bỏ chữ "PROVISIONAL", ghi các quyết định đã dùng cho mọi mô hình, sửa câu về agent thiếu; `EDA_REPORT.txt` sửa câu "80/20 stratify". Sửa đồng thời trong hai script sinh ra báo cáo, chỉ đổi chữ, dữ liệu và kết quả không đổi |
| T05 | Giữ nguyên phần tính toán: T08 và T09 gọi trực tiếp, và Table 3 của T08 đã có chỉ số theo từng lớp |

Các mục chưa làm được bằng code: bài viết (Abstract, Introduction, Related work, Results, Discussion, Conclusion), AI disclosure, contribution statement, video, và xác nhận đề tài trước 20/12. Phần diễn giải kết quả theo đề phải do nhóm tự viết.

## 7. Đối chiếu với kiến thức đã học và cải thiện (16/12, chiều)

Không tìm được trang học liệu của giảng viên trên web; đối chiếu dựa trên nội dung LR Lab và Predictive Modeling Lab đã ghi ngày 9/12 và yêu cầu Track 2.

| Nội dung đã học | Trước | Sau khi cải thiện |
| --- | --- | --- |
| Overfitting (train so với test) | Chỉ có CV | `supplementary/s1`: bảng train, CV, test cho cả ba mô hình; khoảng cách train và test 0.014 (LR), 0.031 (DT), 0.044 (RF) |
| Đọc cây quyết định (nhánh, Gini) | Cây 288 lá, không đọc được | `supplementary/s2`: cây minh hoạ depth 3 và luật dạng chữ |
| Giả định của LR: tuyến tính theo log-odds | Chưa kiểm | `supplementary/s3`: bác bỏ tuyến tính cho lead_time; spline cải thiện CV ROC-AUC 0.832 lên 0.838 |
| Giả định của LR: đa cộng tuyến | Chưa kiểm | VIF của mô hình statsmodels cao nhất 3.40 (Groups), đều dưới 5 |
| So sánh mô hình trung thực | Chỉ có số điểm | `supplementary/s4`: bootstrap ghép cặp; DT hơn LR về ROC-AUC nhưng kém về PR-AUC |
| Giả định chi phí PMS | 100 và 15, không nguồn | `supplementary/s5`: độ nhạy theo tỷ lệ 2 đến 20 |
| Lặp lại kết quả | Grid search L1 lệch ở chữ số thứ 5 giữa hai lần chạy | `random_state` cho liblinear; notebook chạy hai lần cho kết quả giống hệt |

Việc nhóm cần quyết: có dùng LR với spline cho lead_time làm mô hình chính hay chỉ báo cáo như kiểm tra bổ sung. Gợi ý cho bài viết mà không cần code: một câu trong Method nêu rằng liblinear tối thiểu hoá cùng hàm log loss mà lab giải bằng gradient descent; một sơ đồ BPMN của quy trình PMS gắn cờ booking (kiến thức Business IT của môn) do nhóm tự vẽ.

## 8. Rà soát lại sau PR #7 (16/12, 14:10)

Trên bản clone sạch tại `1b033ef`: Table 3 tính lại khớp mọi ô; không có hồ sơ chung giữa train và test; năm script bổ sung, Table 1, Table 2, Figure 1 và kiểm tra dòng trùng chạy lại cho file giống hệt; 16 hình đều 300 DPI; ba notebook không có lỗi; mọi đường dẫn trong hai README tồn tại.

Đã sửa trong lần này:

- Đồng bộ tài liệu: `METHOD_NOTES_FOR_TEAM.md` có cột trạng thái cho 13 mục; `README_VI.md` mục 7 chỉ còn các việc thật sự còn mở; `REVIEW_OF_M3_T05.md` ghi các điểm đã xử lý; câu về XGBoost trong `RESEARCH_QUESTIONS.md` cập nhật theo quyết định của nhóm.
- `run_summary.json` và script của Member 2: `prediction_timing` đổi từ "AT_BOOKING_CREATION" thành "PMS_RECORD_EXCLUDING_POST_BOOKING_FIELDS", khớp với Section 3. Table 1, Table 2 và Figure 1 chạy lại không đổi.

Hạn chế mới cần ghi trong bài: kiểm tra theo thời gian (train đến 2016, test 2017) của cả ba mô hình dùng siêu tham số và ngưỡng đã chọn trên tập train ngẫu nhiên, vốn có cả booking năm 2017. Kết quả theo thời gian vì vậy có thể hơi lạc quan.

## 9. Kiểm tra lần bốn trên `main` sau PR #10 (16/12, 15:30)

Không có commit mới của Châu hoặc Khánh kể từ lần kiểm tra trước; lần này kiểm tra toàn bộ repo cùng file khung bài viết.

**Đã kiểm, đạt**

| Hạng mục | Kết quả |
| --- | --- |
| Table 3 tính lại từ ba file dự đoán | Khớp mọi ô (ROC-AUC, PR-AUC, F1 hai lớp, precision, recall, accuracy, Brier, ma trận nhầm lẫn) |
| y_pred so với xác suất và ngưỡng của từng mô hình | Khớp 100% với ngưỡng chính xác (LR 0.35757, DT 0.3714, RF 0.3574) |
| Ba notebook | 0 ô lỗi, 0 ô chưa chạy |
| 18 hình PNG | Đều 300 DPI |
| `make_exhibits.py`, `checks/test_duplicate_sensitivity.py`, s4, s5, s9 | Chạy lại cho kết quả trùng từng byte |

**Lỗi tìm thấy và đã sửa**

| # | Lỗi | Sửa |
| --- | --- | --- |
| 1 | Table 3 trong file khung bài viết làm tròn sai 4 ô (gõ tay từ CSV 4 chữ số): precision lớp 0 và accuracy của Dummy (0.628 → 0.627), F1 lớp 0 của RF (0.809 → 0.808), Brier của LR (0.152 → 0.151) | Sửa theo giá trị tính lại từ file dự đoán |
| 2 | Ghi chú mục 3.3 của file khung ghi mọi mô hình chạy scikit-learn 1.6.1; thực tế LR chạy 1.9.1 | Ghi đúng hai phiên bản và kết quả s1 (chạy lại LR bằng 1.6.1 cho dự đoán giống hệt) |
| 3 | RF được chọn cấu hình bằng CV với 100 cây nhưng mô hình cuối có 300 cây; grid RF chỉ có 4 cấu hình. Chưa có chỗ nào nhắc nhóm báo cáo điều này (đề bắt buộc nêu cách chọn siêu tham số) | Thêm vào ghi chú mục 3.3, kèm grid của DT |
| 4 | Bản nháp Section 3 vẫn ghi phân tích độ nhạy dòng bất thường là "future work", không nêu thời điểm dự đoán dự kiến, và không nói rõ split có phân tầng không | Thêm kết quả s8, câu "intended prediction point is booking creation", và mô tả 15 split ứng viên. Châu cần đọc lại ba câu này |
| 5 | `feature_policy.csv` và script của Châu vẫn ghi "provisional booking-time allowlist" dù danh sách đã chốt | Đổi thành "booking-time allowlist (team decision)" ở cả script và CSV |
| 6 | `member1_lr_results/README.md` không cảnh báo về hệ số biến tổng và biến thành phần | Thêm dẫn tới s9 |
| 7 | `docs/README.md` trống | Thêm mục lục các tài liệu |

**Rủi ro còn lại cho nhóm**

- Độ dài: bảng và hình bắt buộc chiếm khoảng 3,2 trang; phần chữ còn khoảng 3–4,5 trang cho 5 mục. Nếu vượt 8 trang, rút gọn Table 2 hoặc bỏ bớt các dòng theo khách sạn ở Table 1 trước khi cắt Data and method.
- Chưa có slide và video; chưa có ba mục viết bắt buộc (Ethical statement, AI disclosure, bảng đóng góp đã đồng ý).
- Hai bài tham khảo chưa xác nhận Scopus/WoS (Rahmawati 2025, Baroah 2024).
- Ba quyết định còn mở: spline cho lead_time, tỉ lệ chi phí cho RQ3, duyệt RQ1–RQ3.
