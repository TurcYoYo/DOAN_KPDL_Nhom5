================================================================================
GỢI Ý NGUYÊN LIỆU MÓN ĂN VIỆT NAM
Khai phá luật kết hợp (Association Rule Mining) với Apriori & FP-Growth
================================================================================

I. TỔNG QUAN
--------------------------------------------------------------------------------
Đây là ứng dụng web xây dựng bằng Streamlit, cho phép người dùng:

1. Chọn các nguyên liệu mình đang có sẵn → hệ thống gợi ý thêm nguyên liệu
   nên mua/dùng kèm, dựa trên luật kết hợp khai phá từ 263 công thức món
   ăn Việt Nam (đồng thời gợi ý luôn các món ăn phù hợp với nguyên liệu
   hiện có).

2. So sánh trực quan hiệu suất giữa hai thuật toán khai phá tập phổ biến:
   Apriori và FP-Growth (cùng tham số, cùng dataset).

3. Xem và lọc toàn bộ các luật kết hợp đã khai phá được.

Ứng dụng dùng thư viện mlxtend để thực hiện:
   - TransactionEncoder: chuyển dữ liệu nguyên liệu (dạng chuỗi, ngăn cách
     bởi dấu "|") thành ma trận one-hot (transaction x item).
   - apriori() / fpgrowth(): tìm các tập phổ biến (frequent itemsets) thỏa
     ngưỡng Min Support.
   - association_rules(): từ các tập phổ biến, sinh ra các luật kết hợp
     dạng A -> B, kèm các chỉ số Support, Confidence, Lift.

Ba tham số người dùng có thể điều chỉnh ở sidebar:
   - Min Support     : tỷ lệ tối thiểu công thức chứa tập nguyên liệu.
   - Min Confidence  : độ tin cậy tối thiểu của luật (xác suất có B khi đã
                        có A).
   - Min Lift        : độ đo mức độ liên quan thực sự giữa A và B (>1 là
                        có ý nghĩa).


II. CẤU TRÚC FILE CẦN CÓ
--------------------------------------------------------------------------------
project/
├── app.py                          (file code chính - file này)
└── dataset_vietnamesefood.csv      (dataset, BẮT BUỘC, đặt cùng cấp với app.py)

File CSV cần có ít nhất 2 cột:
   - recipe       : tên món ăn
   - ingredients  : danh sách nguyên liệu, ngăn cách bởi dấu "|"
                    Ví dụ: "tỏi|nước mắm|tôm|hành lá|đường"


III. YÊU CẦU HỆ THỐNG
--------------------------------------------------------------------------------
- Python 3.9 trở lên
- Các thư viện:
    streamlit
    pandas
    mlxtend
    altair


IV. HƯỚNG DẪN CÀI ĐẶT
--------------------------------------------------------------------------------
Bước 1: Cài Python (nếu chưa có)
   - Tải tại: https://www.python.org/downloads/
   - Khi cài, nhớ tick chọn "Add Python to PATH".

Bước 2 (khuyến nghị): Tạo môi trường ảo để tránh xung đột thư viện
   Windows:
       python -m venv venv
       venv\Scripts\activate

   macOS / Linux:
       python3 -m venv venv
       source venv/bin/activate

Bước 3: Cài các thư viện cần thiết
   pip install streamlit pandas mlxtend altair

Bước 4: Đặt file dataset
   - Copy file "dataset_vietnamesefood.csv" vào cùng thư mục với file
     app.py (file code chính của ứng dụng).


V. CHẠY ỨNG DỤNG
--------------------------------------------------------------------------------
Tại thư mục chứa app.py, chạy lệnh:

   streamlit run app.py

Sau khi chạy, terminal sẽ hiển thị đường dẫn dạng:
   Local URL: http://localhost:8501

Mở đường dẫn đó bằng trình duyệt (Chrome/Edge/Firefox) để sử dụng ứng dụng.
Nhấn Ctrl + C trong terminal để dừng ứng dụng.


VI. HƯỚNG DẪN SỬ DỤNG NHANH
--------------------------------------------------------------------------------
1. Ở sidebar bên trái:
   - Chọn thuật toán: FP-Growth (khuyến nghị, nhanh hơn) hoặc Apriori.
   - Điều chỉnh Min Support / Min Confidence / Min Lift nếu muốn nhiều
     hoặc ít luật kết hợp hơn.
     (Giảm Min Support / Min Confidence -> nhiều luật hơn nhưng có thể
      kém tin cậy hơn.)

2. Tab "Gợi ý nguyên liệu":
   - Chọn các nguyên liệu bạn đang có (vd: tôm, tỏi, nước mắm).
   - Nhấn "Tìm gợi ý" để xem:
       + Nguyên liệu nên thêm (kèm % độ tin cậy)
       + Các món ăn phù hợp, xếp theo % nguyên liệu khớp
       + Bảng chi tiết các luật kết hợp được áp dụng

3. Tab "So sánh thuật toán":
   - Nhấn "Chạy so sánh" để xem thời gian chạy, số luật, số tập phổ biến
     của Apriori và FP-Growth với cùng tham số hiện tại, kèm biểu đồ.

4. Tab "Tất cả luật kết hợp":
   - Xem toàn bộ các luật đã khai phá, có thể lọc theo tên nguyên liệu.


VII. XỬ LÝ LỖI THƯỜNG GẶP
--------------------------------------------------------------------------------
- Lỗi "FileNotFoundError: dataset_vietnamesefood.csv"
   -> Kiểm tra file CSV đã được đặt đúng cùng thư mục với app.py chưa.

- Lỗi "ModuleNotFoundError: No module named 'mlxtend'" (hoặc streamlit,
  pandas, altair...)
   -> Chạy lại: pip install streamlit pandas mlxtend altair
   -> Đảm bảo đang ở đúng môi trường ảo (venv) đã activate.

- Sidebar báo "Số luật: 0" hoặc tab "Tìm gợi ý" báo "Không có luật nào"
   -> Thử giảm Min Support và/hoặc Min Confidence ở sidebar để có nhiều
      luật kết hợp hơn.

- Trang chạy nhưng không cập nhật khi đổi dataset
   -> Streamlit cache dữ liệu bằng @st.cache_data. Nhấn "C" hoặc dùng menu
      góc phải > "Rerun"/"Clear cache" rồi tải lại trang.


VIII. GHI CHÚ
--------------------------------------------------------------------------------
- Apriori và FP-Growth cho ra CÙNG kết quả luật kết hợp, chỉ khác nhau về
  cách tính (FP-Growth dùng cấu trúc FP-Tree, không sinh tập ứng viên nên
  thường nhanh hơn với dữ liệu lớn).
- Phần "Món ăn phù hợp" hoạt động độc lập với luật kết hợp (chỉ dựa trên %
  nguyên liệu khớp), nên luôn cho ra kết quả ngay cả khi không có luật nào
  khớp với nguyên liệu người dùng chọn.
================================================================================
