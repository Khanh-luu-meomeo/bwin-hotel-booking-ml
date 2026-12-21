const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType,
  WidthType, BorderStyle, LineRuleType, ShadingType, LevelFormat, Footer, PageNumber, HeadingLevel,
} = require("docx");

const FONT = "Times New Roman";
const W = 9072; // A4 width minus 2 x 2.5 cm
const NOTE_FILL = "FFF4CC";

// ---------- helpers ----------
const p = (text, o = {}) => new Paragraph({ children: [new TextRun({ text, ...o.run })], ...o.para });
const runs = (parts) => parts.map((x) => (typeof x === "string" ? new TextRun(x) : new TextRun(x)));
const h1 = (t, opts = {}) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)], ...opts });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const noteRun = (t, extra = {}) => new TextRun({ text: t, italics: true, color: "595959", size: 20, ...extra });
const note = (t) => new Paragraph({
  shading: { type: ShadingType.CLEAR, color: "auto", fill: NOTE_FILL },
  spacing: { before: 60, after: 60 },
  children: [noteRun("[GHI CHÚ – xoá trước khi nộp] ", { bold: true }), noteRun(t)],
});
const noteBullet = (t) => new Paragraph({
  numbering: { reference: "notebullets", level: 0 },
  shading: { type: ShadingType.CLEAR, color: "auto", fill: NOTE_FILL },
  spacing: { before: 0, after: 20 },
  children: [noteRun(t)],
});
const placeholder = (t) => new Paragraph({
  children: [new TextRun({ text: t, color: "C00000" })],
});
const tCaption = (n, t) => new Paragraph({
  keepNext: true, spacing: { before: 200, after: 80 },
  children: [new TextRun({ text: `Table ${n}. `, bold: true }), new TextRun(t)],
});
const fCaption = (n, t) => new Paragraph({
  spacing: { before: 80, after: 200 },
  children: [new TextRun({ text: `Figure ${n}. `, bold: true }), new TextRun(t)],
});
const border = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
const borders = { top: border, bottom: border, left: border, right: border };

function table(headers, rows, widths, opts = {}) {
  const size = opts.size || 18;
  const mk = (txt, i, head, rowIdx) => new TableCell({
    borders,
    width: { size: widths[i], type: WidthType.DXA },
    shading: head ? { type: ShadingType.CLEAR, color: "auto", fill: "E7E6E6" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({
      spacing: { before: 0, after: 0, line: 240 },
      alignment: i === 0 || opts.leftAll ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(txt), bold: head || (opts.boldRow === rowIdx), size })],
    })],
  });
  return new Table({
    width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA },
    columnWidths: widths,
    rows: [
      new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => mk(h, i, true)) }),
      ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((c, i) => mk(c, i, false, ri)) })),
    ],
  });
}
const tnote = (t) => new Paragraph({ spacing: { before: 60, after: 160 }, children: [new TextRun({ text: t, size: 18 })] });
const img = (file, wpx, hpx) => new Paragraph({
  alignment: AlignmentType.CENTER, keepNext: true, spacing: { line: 240, lineRule: LineRuleType.AUTO, before: 120, after: 0 },
  children: [new ImageRun({ type: "png", data: fs.readFileSync(require("path").join(__dirname, file)), transformation: { width: wpx, height: hpx } })],
});

// ---------- data ----------
const t1 = [
  ["Source", "Hotel Booking Demand dataset (Antonio et al., 2019b), Data in Brief"],
  ["Licence and anonymisation", "CC BY 4.0; personal identifiers removed by the data authors before release"],
  ["Setting", "Two hotels in Portugal: a city hotel and a resort hotel"],
  ["Arrival period", "July 2015 to August 2017"],
  ["Rows (bookings)", "119,390"],
  ["Original variables", "32 (including the target)"],
  ["Model inputs", "23 (14 numeric, 9 categorical); 388 columns after one-hot encoding"],
  ["Excluded variables", "10: reservation_status, reservation_status_date, assigned_room_type, booking_changes, days_in_waiting_list, total_of_special_requests, country, company, adr, required_car_parking_spaces"],
  ["Target", "is_canceled (1 = cancelled, 0 = not cancelled)"],
  ["Class balance, all bookings", "Cancelled 44,224 (37.04%); not cancelled 75,166 (62.96%)"],
  ["City hotel", "79,330 bookings, 41.73% cancelled"],
  ["Resort hotel", "40,060 bookings, 27.76% cancelled"],
  ["Training set", "95,605 bookings (80.08%), 36.99% cancelled"],
  ["Test set", "23,785 bookings (19.92%), 37.25% cancelled"],
];
const t2 = [
  ["1", "Load and validate", "Read the CSV; check that is_canceled holds only 0 and 1", "All 119,390 rows kept"],
  ["2", "Flag anomalies (not removed)", "Count zero-guest rows, negative ADR and exact duplicates", "180 zero-guest, 1 negative ADR, 31,994 exact duplicates; all retained"],
  ["3", "Engineer features", "total_nights = weekend + week nights; total_guests = adults + children + babies (missing if any count is missing)", "2 new variables; components kept"],
  ["4", "Recode agent", "Agent ID as a category; missing ID as its own category", "No agent ID imputed"],
  ["5", "Select inputs", "Select PMS inputs for intended booking-time prediction; drop outcome fields and fields that may be updated after booking", "23 inputs kept, 10 excluded"],
  ["6", "Group-aware split", "Identical input profiles stay in one partition; GroupShuffleSplit, 20% test, best of 15 candidate splits by size and class rate; seed 42", "95,605 train / 23,785 test; 0 shared profiles"],
  ["7", "Numeric preprocessing (train only)", "Median imputation, then standardisation", "14 numeric inputs"],
  ["8", "Categorical preprocessing (train only)", "Constant '__MISSING__' imputation, then one-hot encoding; unseen test categories ignored", "9 categorical inputs; 388 columns in total"],
  ["9", "Transform test set", "Apply the training-fitted preprocessor to the test set", "No test information used in fitting"],
  ["10", "Cross-validation", "Steps 7 and 8 refit inside each training fold of 5-fold StratifiedGroupKFold (groups = identical input profiles)", "Used for tuning and threshold choice"],
];
// Table 3, transposed: metric rows x model columns (test set, n = 23,785)
const t3 = [
  ["Decision threshold", "0.50", "0.358", "0.371", "0.357"],
  ["Precision, not cancelled (0)", "0.627", "0.823", "0.833", "0.844"],
  ["Recall, not cancelled (0)", "1.000", "0.776", "0.771", "0.776"],
  ["F1, not cancelled (0)", "0.771", "0.799", "0.801", "0.808"],
  ["Precision, cancelled (1)", "0.000", "0.656", "0.657", "0.668"],
  ["Recall, cancelled (1)", "0.000", "0.719", "0.740", "0.757"],
  ["F1, cancelled (1)", "0.000", "0.686", "0.696", "0.710"],
  ["Macro F1", "0.386", "0.743", "0.748", "0.759"],
  ["Accuracy", "0.627", "0.755", "0.759", "0.769"],
  ["ROC-AUC", "0.500", "0.826", "0.831", "0.853"],
  ["Average precision", "0.373", "0.796", "0.785", "0.821"],
  ["Brier score", "0.234", "0.151", "0.149", "0.146"],
  ["Expected calibration error", "0.003", "0.020", "0.018", "0.050"],
  ["TN / FP / FN / TP", "14,925 / 0 / 8,860 / 0", "11,588 / 3,337 / 2,489 / 6,371", "11,503 / 3,422 / 2,305 / 6,555", "11,586 / 3,339 / 2,150 / 6,710"],
];
const t4 = [
  ["deposit_type", "Non Refund vs No Deposit", "1", "363.32 [103.88, 1270.72]", "not in model", "N/A"],
  ["customer_type", "Contract vs Transient", "2", "0.38 [0.27, 0.53]", "0.21 [0.11, 0.42]", "Yes"],
  ["customer_type", "Transient-Party vs Transient", "2", "0.57 [0.29, 1.13]", "0.14 [0.09, 0.22]", "Yes"],
  ["lead_time", "per +100 days", "3", "1.41 [1.20, 1.66]", "1.62 [1.44, 1.82]", "Yes"],
  ["market_segment", "Groups vs Direct", "5", "1.78 [1.08, 2.94]", "10.72 [7.80, 14.73]", "Yes"],
  ["market_segment", "Online TA vs Direct", "5", "2.68 [2.09, 3.43]", "2.48 [1.75, 3.51]", "Yes"],
  ["previous_cancellations", "per previous cancellation", "6", "15.76 [3.56, 69.82]", "22.31 [5.55, 89.59]", "Yes"],
  ["previous_bookings_not_canceled", "per previous booking", "14", "0.55 [0.33, 0.92]", "0.50 [0.29, 0.84]", "Yes"],
  ["is_repeated_guest", "yes vs no", "20", "0.44 [0.24, 0.79]", "0.30 [0.17, 0.54]", "Yes"],
];

// References: [before-italic, italic, after]
const refs = [
  ["Ampountolas, A. (2025). Predicting hotel booking cancellations: A comprehensive machine learning approach. ", "Journal of Revenue and Pricing Management, 24", "(6), 539–550. https://doi.org/10.1057/s41272-025-00532-x"],
  ["Ampountolas, A., & Legg, M. (2026). A comprehensive approach to enhancing short-term hotel cancellation forecasts through dynamic machine learning models. ", "Tourism Economics, 32", "(2), 321–341. https://doi.org/10.1177/13548166251318768"],
  ["Antonio, N., de Almeida, A., & Nunes, L. (2019a). An automated machine learning based decision support system to predict hotel booking cancellations. ", "Data Science Journal, 18", ", Article 32. https://doi.org/10.5334/dsj-2019-032"],
  ["Antonio, N., de Almeida, A., & Nunes, L. (2019b). Hotel booking demand datasets. ", "Data in Brief, 22", ", 41–49. https://doi.org/10.1016/j.dib.2018.11.126"],
  ["Baroah, H. M. L., & Hakim, L. (2024). Feature selection based on artificial bee colony and gradient boosting decision tree for hotel reservation cancellation prediction using random forest. ", "MATICS: Jurnal Ilmu Komputer dan Teknologi Informasi, 16", "(2), 122–127. https://doi.org/10.18860/mat.v16i2.28862"],
  ["Breiman, L. (2001). Random forests. ", "Machine Learning, 45", "(1), 5–32. https://doi.org/10.1023/A:1010933404324"],
  ["Chen, S., Ngai, E. W. T., Ku, Y., Xu, Z., Gou, X., & Zhang, C. (2023). Prediction of hotel booking cancellations: Integration of machine learning and probability model based on interpretable feature interaction. ", "Decision Support Systems, 170", ", Article 113959. https://doi.org/10.1016/j.dss.2023.113959"],
  ["C-Sánchez, E., & Sánchez-Medina, A. J. (2024). Detecting short-notice cancellation in hotels with machine learning. ", "Engineering Proceedings, 68", "(1), Article 43. https://doi.org/10.3390/engproc2024068043"],
  ["C.-Sánchez, E., Sánchez-Medina, A. J., & Romero-Domínguez, L. (2022). Forecasting hotel-booking cancelations using personal name records: An artificial intelligence approach. In J. L. Reis, E. Parra López, L. Moutinho, & J. P. Marques dos Santos (Eds.), ", "Marketing and smart technologies: Proceedings of ICMarkTech 2021", " (Vol. 1, pp. 3–14). Springer. https://doi.org/10.1007/978-981-16-9268-0_1"],
  ["Duong, T. N., & Phan, D. T. (2026). AI-driven prediction of hotel booking cancellations and time-to-cancellation using a two-stage deep learning framework. ", "Information Technology & Tourism, 28", "(2), Article 54. https://doi.org/10.1007/s40558-026-00394-y"],
  ["Gómez-Talal, I., Azizsoltani, M., Talón-Ballestero, P., & Singh, A. (2025). Machine learning in hospitality: Interpretable forecasting of booking cancellations. ", "IEEE Access, 13", ", 26622–26638. https://doi.org/10.1109/ACCESS.2025.3536094"],
  ["Herrera, A., Arroyo, Á., Jiménez, A., & Herrero, Á. (2024). Forecasting hotel cancellations through machine learning. ", "Expert Systems, 41", "(9), Article e13608. https://doi.org/10.1111/exsy.13608"],
  ["Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. ", "Patterns, 4", "(9), Article 100804. https://doi.org/10.1016/j.patter.2023.100804"],
  ["Kundu, S., Roy, S., Shukla, A., & Mateen, A. (2025). Unveiling cancellation dynamics: A two-stage model for predictive analytics. ", "Data & Knowledge Engineering, 160", ", Article 102467. https://doi.org/10.1016/j.datak.2025.102467"],
  ["Liu, Z., De Bock, K. W., & Zhang, L. (2025). Explainable profit-driven hotel booking cancellation prediction based on heterogeneous stacking-based ensemble classification. ", "European Journal of Operational Research, 321", "(1), 284–301. https://doi.org/10.1016/j.ejor.2024.08.026"],
  ["Liu, Z., Jiang, P., Wang, J., Du, Z., Niu, X., & Zhang, L. (2023). Hospitality order cancellation prediction from a profit-driven perspective. ", "International Journal of Contemporary Hospitality Management, 35", "(6), 2084–2112. https://doi.org/10.1108/IJCHM-06-2022-0737"],
  ["Rahmawati, E., & Nurohim, G. S. (2025). Optimization of prediction for cancellation of hotel room reservation using decision tree with feature selection and resampling. ", "Jurnal Sistem Informasi Bisnis, 15", "(2), 211–215. https://doi.org/10.14710/vol15iss2pp211-215"],
  ["Sánchez, E. C., Sánchez-Medina, A. J., & Pellejero, M. (2020). Identifying critical hotel cancellations using artificial intelligence. ", "Tourism Management Perspectives, 35", ", Article 100718. https://doi.org/10.1016/j.tmp.2020.100718"],
  ["Sánchez-Medina, A. J., & C-Sánchez, E. (2020). Using machine learning and big data for efficient forecasting of hotel booking cancellations. ", "International Journal of Hospitality Management, 89", ", Article 102546. https://doi.org/10.1016/j.ijhm.2020.102546"],
  ["Silvestre, P., Antonio, N., & Carrasco, P. (2026). Navigating uncertainty: Enhancing hotel cancellation predictions with adaptive machine learning. ", "Information Technology & Tourism, 28", "(1), Article 9. https://doi.org/10.1007/s40558-025-00349-9"],
  ["van den Goorbergh, R., van Smeden, M., Timmerman, D., & Van Calster, B. (2022). The harm of class imbalance corrections for risk prediction models: Illustration and simulation using logistic regression. ", "Journal of the American Medical Informatics Association, 29", "(9), 1525–1534. https://doi.org/10.1093/jamia/ocac093"],
  ["Yang, D., & Miao, X. (2024). Predicting hotel booking cancellations using tree-based neural network. ", "PeerJ Computer Science, 10", ", Article e2473. https://doi.org/10.7717/peerj-cs.2473"],
  ["Yoo, M., Singh, A. K., & Loewy, N. (2024). Predicting hotel booking cancelation with machine learning techniques. ", "Journal of Hospitality and Tourism Technology, 15", "(1), 54–69. https://doi.org/10.1108/JHTT-07-2022-0227"],
];
const refPara = (r) => new Paragraph({
  indent: { left: 567, hanging: 567 }, spacing: { after: 80 },
  children: [new TextRun(r[0]), new TextRun({ text: r[1], italics: true }), new TextRun(r[2])],
});

// ---------- document body ----------
const body = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: [new TextRun({ text: "Predicting Hotel Booking Cancellations Using Machine Learning", bold: true, size: 32 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun("Nguyễn Đặng Quốc Đạt (106240045), Vương Hồng Châu (103240517), Lưu Ngọc Phương Khánh (106240260)")] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [new TextRun("Team 33 · Business IT 1 (BWIN) · Vietnamese-German University")] }),
  note("File khung theo đúng định dạng đề bài: A4, lề 2,5 cm, một cột, Times New Roman 11 pt, giãn dòng 1,15, heading đánh số tối đa 3 cấp, chú thích bảng ở trên và hình ở dưới. Bảng 1–4 và Hình 1–2 lấy nguyên từ repo. Chữ đỏ là chỗ nhóm tự viết; ô vàng là ghi chú, xoá hết trước khi nộp. Theo quy định GenAI của đề, phần phân tích và diễn giải phải do nhóm viết. Kiểm tra lại họ tên, mã số và thứ tự tác giả (người đầu tiên là người liên hệ)."),
  new Paragraph({ spacing: { before: 120 }, children: [new TextRun({ text: "Abstract", bold: true })] }),
  placeholder("[150–200 từ, viết sau cùng: vấn đề, cách làm, kết quả có số hoặc thứ hạng, ý nghĩa.]"),
  note("Số có thể dùng: ROC-AUC trên test LR 0,826, DT 0,831, RF 0,853; F1 lớp huỷ 0,686 / 0,696 / 0,710; Dummy ROC-AUC 0,500. Đề trừ điểm abstract chỉ nói \"results are presented\"."),
  new Paragraph({ spacing: { before: 120 }, children: [new TextRun({ text: "Keywords: ", bold: true }), new TextRun({ text: "[4–6 từ khoá]", color: "C00000" })] }),

  h1("1 Introduction"),
  note("Khoảng 0,75 trang. Cần có: vấn đề và bối cảnh (huỷ phòng, overbooking, doanh thu); vì sao quan trọng; khoảng trống do nhóm tự xác định sau khi đọc nguồn; không so sánh trực tiếp accuracy với ROC-AUC hoặc suy ra leakage chỉ từ chênh lệch chỉ số; đóng góp của bài; ba câu hỏi nghiên cứu. Bản nháp RQ ở docs/member1_dat/RESEARCH_QUESTIONS.md (chờ Châu và Khánh duyệt). Thời điểm dự đoán dự kiến: lúc khách đặt phòng."),
  placeholder("[Nhóm tự viết.]"),

  h1("2 Related work"),
  note("Khoảng 1,25 trang, kết thúc bằng khoảng trống nghiên cứu. Đề chấm cả tài liệu về phương pháp lẫn lĩnh vực. Nguồn và ghi chú từng bài: sheet References_APA7 và docs/member1_dat/LITERATURE_REVIEW_TABLE.md. Gợi ý nhóm ý: (a) các nghiên cứu dự đoán huỷ phòng và độ chính xác báo cáo; (b) rò rỉ dữ liệu và cách chia dữ liệu (Kapoor & Narayanan, 2023; Yang & Miao, 2024); (c) ngưỡng và chi phí (Liu et al., 2023; Liu et al., 2025); (d) xử lý mất cân bằng lớp (van den Goorbergh et al., 2022)."),
  placeholder("[Nhóm tự viết.]"),

  h1("3 Data and method"),
  note("Khoảng 2 trang; đây là mục giám khảo đọc kỹ nhất (pipeline 25%, đánh giá 20%)."),
  h2("3.1 Data"),
  note("Phải nêu nguồn, giấy phép, dữ liệu đã ẩn danh và không cố nhận diện lại ai (yêu cầu đạo đức của Track 2). Nhắc tới Table 1 trong câu."),
  placeholder("[Nhóm tự viết.]"),
  tCaption(1, "Dataset summary"),
  table(["Item", "Value"], t1, [2400, W - 2400], { leftAll: true }),
  tnote("Source: Antonio et al. (2019b), licensed under CC BY 4.0; counts computed by the authors."),

  h2("3.2 Preprocessing and leakage control"),
  note("Câu bắt buộc theo checklist của đề: mọi bước tiền xử lý chỉ fit trên tập train (và fit lại trong từng fold khi cross-validation). Nói rõ split: group-aware, gần phân tầng (tỉ lệ huỷ train 36,99%, test 37,25%), không phải stratify=y chính xác. Nói lý do giữ 31.994 dòng trùng và 181 dòng bất thường, kèm kết quả độ nhạy s8 (ROC-AUC đổi tối đa 0,0003 khi bỏ 181 dòng; −0,005 đến −0,010 khi bỏ dòng trùng khỏi train; thứ hạng không đổi). Thời điểm dự đoán dự kiến là lúc đặt phòng; dữ liệu lưu trạng thái trước ngày đến nên chỉ xấp xỉ."),
  placeholder("[Nhóm tự viết.]"),
  img("../paper_exhibits/fig1_pipeline_300dpi.png", 600, Math.round(600 * 1170 / 3270)),
  fCaption(1, "Pipeline from raw data to evaluation (AP = average precision)"),
  tCaption(2, "Preprocessing steps in the order applied"),
  table(["Step", "Operation", "Detail", "Result"], t2, [600, 2000, 4072, 2400], { size: 17 }),
  tnote("Steps 7 and 8 are fitted on the training data only; step 10 refits them inside every cross-validation fold."),

  h2("3.3 Models and tuning"),
  note("Phải nêu siêu tham số và cách chọn, và seed. LR: L2, C = 0,1, không class weight, solver liblinear; grid C ∈ {0,01; 0,1; 1; 10} × {L1, L2} × {none, balanced}; trong các cấu hình cách ROC-AUC tốt nhất không quá 0,001 thì ưu tiên không trọng số rồi đến C lớn nhất. DT: max_depth 12, min_samples_leaf 25 (grid depth {8; 12; 16; 20} × leaf {10; 25; 50}). RF: 300 cây, max_depth 24, min_samples_leaf 5, max_features sqrt; 4 cấu hình được so trong CV với 100 cây, cấu hình tốt nhất được huấn luyện lại với 300 cây (phải nói rõ điều này). Chọn theo ROC-AUC trên 5-fold StratifiedGroupKFold; seed 42. Phiên bản: LR chạy với scikit-learn 1.9.1, DT/RF/SHAP với 1.6.1; chạy lại LR bằng 1.6.1 cho kết quả giống hệt (s1). Baseline: Dummy (lớp đa số). Không resampling; ngưỡng chọn trên dự đoán out-of-fold. Biến tổng và biến thành phần: chỉ diễn giải qua mô hình statsmodels hoặc hiệu ứng gộp s9."),
  placeholder("[Nhóm tự viết.]"),

  h2("3.4 Evaluation design"),
  note("Chỉ số: precision, recall, F1 từng lớp, macro F1, ROC-AUC, average precision (AP), Brier, ECE. Ngưỡng F1 của mỗi mô hình chọn trên dự đoán out-of-fold của train; tập test chính được giữ ngoài tuning; các kiểm tra bổ sung trên test phải ghi rõ là sensitivity hoặc mô tả, không dùng để chọn lại mô hình. Kiểm tra độ vững: chia theo thời gian (train ≤ 2016, test 2017), bỏ deposit_type, mỗi hồ sơ trùng giữ một dòng, paired bootstrap 2.000 lần. Ngưỡng theo tỉ lệ chi phí C_FP:C_FN cho RQ3 (nhóm chưa chốt tỉ lệ)."),
  placeholder("[Nhóm tự viết.]"),

  h1("4 Results and discussion"),
  note("Khoảng 2,25 trang. Dùng \"associated with\", không viết \"causes\" hay \"drives\" (đề trừ điểm khi đọc độ quan trọng như nguyên nhân). Mọi bảng và hình phải được nhắc trong câu."),
  h2("4.1 Model performance"),
  placeholder("[Nhóm tự viết.]"),
  tCaption(3, "Test-set results for every model (n = 23,785)"),
  table(["Metric", "Dummy (majority)", "Logistic regression", "Decision tree", "Random forest"], t3, [2472, 1500, 1700, 1700, 1700], { size: 17 }),
  tnote("The LR, DT and RF thresholds were chosen to maximise F1 on out-of-fold training predictions; the majority baseline uses 0.50. Class 1 = cancelled."),
  img("../member3_rf_dt_results/figures/fig_t08_confusion_matrices_300dpi.png", 600, Math.round(600 * 1292 / 4637)),
  fCaption(2, "Confusion matrices on the test set (n = 23,785), LR, DT and RF at their respective thresholds"),
  note("Số liệu thêm (đã kiểm): paired bootstrap RF − LR ROC-AUC +0,027 [0,024; 0,030]; DT − LR ROC-AUC +0,004 [0,001; 0,008] nhưng AP −0,012 [−0,015; −0,008]. Train / CV / test ROC-AUC: LR 0,840 / 0,831 / 0,826; DT 0,862 / 0,838 / 0,831; RF 0,897 / 0,853 / 0,853."),

  h2("4.2 Robustness"),
  note("ROC-AUC test: chia theo thời gian LR 0,797, DT 0,801, RF 0,815; bỏ deposit_type 0,805 / 0,802 / 0,837; mỗi hồ sơ trùng một dòng 0,758 / 0,764 / 0,782. Kiểm tra theo thời gian dùng lại tham số và ngưỡng từ split ngẫu nhiên có dữ liệu 2017 trong train; trình bày là temporal sensitivity, không phải strict out-of-time validation. LR với spline cho lead_time: CV 0,8317 → 0,8379; CSV hiện chỉ ghi test 0,83 cho cả hai mô hình. Chạy lại s3 sau khi sửa độ chính xác khi xuất CSV trước khi trích dẫn thêm chữ số."),
  placeholder("[Nhóm tự viết.]"),

  h2("4.3 Factors associated with cancellation"),
  placeholder("[Nhóm tự viết lời đọc Table 4 – đề yêu cầu \"with your reading of them\".]"),
  tCaption(4, "Logistic-regression odds ratios and random-forest SHAP ranks"),
  table(["Attribute", "Level or unit", "RF SHAP rank", "LR OR with deposit_type [95% CI]", "LR OR without deposit_type [95% CI]", "Same OR direction"], t4, [1900, 1900, 900, 1720, 1720, 932], { size: 16 }),
  tnote("Odds ratios from an unpenalised logistic regression on the training set with cluster-robust standard errors by agent; total_nights is used instead of its components. SHAP ranks are by mean absolute SHAP value per booking attribute for the random forest. Same OR direction compares the two LR specifications, not the sign of SHAP values."),
  note("Không diễn giải riêng hệ số sklearn của total_nights, total_guests và các biến thành phần (s9: hệ số total_guests âm nhưng thêm một người lớn làm OR 1,097). Non Refund được ghi là huỷ ở 99,4% trường hợp; vì vậy có bảng không có deposit_type."),

  h2("4.4 Decision threshold for PMS use"),
  note("RQ3. Cảnh báo nhầm không đồng nghĩa với overbooking. Ngưỡng theo chi phí trên dự đoán out-of-fold của LR: 1:3 → 0,32; 1:2 → 0,35; 1:1 → 0,48; 2:1 → 0,61; 3:1 và 5:1 → 0,69. RF tại 2:1 → 0,53. Ở ngưỡng RF từ 0,6 trở lên, 85–95% booking bị gắn cờ là Non Refund. Tỉ lệ giá trị/chi phí 100/15 trong mô phỏng PMS là giả định chưa có nguồn; s5 chọn ngưỡng mô tả trên test, không phải quy tắc triển khai đã kiểm định. Nhóm cần chốt tỉ lệ và nêu lý do."),
  placeholder("[Nhóm tự viết.]"),

  h2("4.5 Comparison with prior work"),
  note("Nhóm tự đối chiếu các nghiên cứu đã đọc; kiểm tra tính tương thích của tập dữ liệu, thời điểm dự báo, split, metrics và bằng chứng về kiểm soát leakage trước khi so sánh."),
  placeholder("[Nhóm tự viết.]"),

  h1("5 Conclusion and limitations"),
  note("Khoảng 0,5 trang: câu trả lời cho từng RQ, hạn chế, hướng tiếp theo. Hạn chế đã ghi nhận: dữ liệu là trạng thái trước ngày đến; split chính không theo thời gian; arrival_date_year là biến đầu vào; không có mã booking nên không phân biệt được dòng trùng thật hay lỗi; Non Refund gần như luôn là huỷ; lead_time không tuyến tính trong log-odds; giả định chi phí PMS chưa có nguồn; chỉ hai khách sạn ở một quốc gia."),
  placeholder("[Nhóm tự viết.]"),

  h1("Acknowledgements"),
  placeholder("[Tuỳ chọn.]"),

  h1("Ethical statement"),
  note("Đặt sau Acknowledgements, trước References. Nêu: đây là bài tập môn học; dữ liệu công khai, giấy phép CC BY 4.0, đã được tác giả gốc ẩn danh; nhóm không thu thập dữ liệu cá nhân và không cố nhận diện lại ai; vì vậy không xin phê duyệt đạo đức chính thức."),
  placeholder("[Nhóm tự viết.]"),

  h1("Generative AI disclosure"),
  note("Bắt buộc, đặt trước References: nêu tên công cụ và mục đích (ví dụ: chỉnh ngôn ngữ, gỡ lỗi code, tìm tài liệu rồi tự đọc). Liệt kê đúng những gì nhóm đã dùng. Không khai báo là vi phạm."),
  placeholder("[Nhóm tự viết.]"),

  h1("References"),
  note("Danh sách đủ 22 mục còn giữ trong sheet + Breiman (2001) là tài liệu nền tảng nếu nhóm trích RF (23 DOI trả metadata từ Crossref ngày 20/12/2026; vẫn cần đối chiếu trích dẫn và điều kiện nguồn). Chỉ giữ mục thực sự được trích trong bài. Cần xử lý: Rahmawati & Nurohim (2025) và Baroah & Hakim (2024) được đánh dấu cảnh báo về Scopus/WoS trong sheet, cần xác minh lại (bài thay thế: mục E của REFERENCES_APA7_MEMBER1.md); C.-Sánchez et al. (2022) đã được bổ sung thông tin biên tập; đối chiếu cách viết tên tác giả theo từng bài gốc. Bỏ hai mục cảnh báo thì còn 20 mục trong sheet, hoặc 21 mục trong template nếu giữ Breiman (2001). Chỉ đếm các nguồn đủ điều kiện và thực sự được trích."),
  ...refs.map(refPara),

  h1("Contribution statement", { pageBreakBefore: true }),
  note("Bảng dưới ghi theo Task Tracker (phân công, chưa phải việc thực tế đã làm). Cả nhóm sửa theo thực tế và đồng ý trước khi nộp; video (T-16) do cả nhóm làm."),
  table(["Member (student ID)", "Contribution"], [
    ["Nguyễn Đặng Quốc Đạt (106240045)", "Research questions (T-03); logistic regression (T-07); literature search (T-01, shared) and reference check (References APA 7); Introduction, Related work, Abstract and Keywords (T-10); LR robustness (T-13) and LR interpretation (T-14); LR conclusion review"],
    ["Vương Hồng Châu (103240517)", "Team registration and contact (T-02); exploratory analysis (T-04) and EDA figures (T-04); preprocessing and data split (T-06); Data and method section and Ethical statement (T-11); literature search (T-01, shared)"],
    ["Lưu Ngọc Phương Khánh (106240260)", "Evaluation framework (T-05); decision tree and random forest with Table 3 (T-08); SHAP and PMS threshold analysis (T-09); model comparison (T-12), joint robustness (T-13), RF interpretation (T-14), PMS decisions and Conclusion; assembly and formatting (T-15); literature search (T-01, shared)"],
  ], [3000, W - 3000], { leftAll: true }),
];

const doc = new Document({
  creator: "Team 33",
  title: "BWIN Team 33 Paper",
  styles: {
    default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { line: 276, lineRule: LineRuleType.AUTO, after: 120 } } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 26, bold: true }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 23, bold: true }, paragraph: { spacing: { before: 180, after: 80 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "notebullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1417, bottom: 1417, left: 1417, right: 1417 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18 })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(require("path").join(__dirname, "BWIN_Team33_Paper_TEMPLATE.docx"), b); console.log("written"); });
