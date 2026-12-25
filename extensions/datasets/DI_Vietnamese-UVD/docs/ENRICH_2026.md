# Làm giàu dữ liệu từ điển 2026

Khảo sát trên phiên bản 2026.1.0 (79.367 mục, 48.036 mục chưa có định nghĩa), ngày 2026-12-25.

## Các mục thiếu định nghĩa

Phân loại tự động bằng quy tắc trong `scripts/survey_missing.py`, nên có sai số ở ranh giới giữa các nhóm. Tần suất đếm chuỗi âm tiết trong `UTS_WTK` bản `large` (100.000 câu báo chí, 2,3 triệu token).

| Nhóm | Số mục | Có xuất hiện | ≥ 10 lần | ≥ 100 lần | Có trong Wiktionary tiếng Việt |
|---|---:|---:|---:|---:|---:|
| Từ ghép 2-3 âm tiết | 28.447 | 6.525 | 1.350 | 169 | 9.256 |
| Thành ngữ, tục ngữ, cụm từ dài | 9.196 | 576 | 15 | 0 | 956 |
| Tên riêng | 5.694 | 1.155 | 242 | 39 | 4.545 |
| Thuật ngữ, từ mượn, viết tắt | 2.493 | 194 | 53 | 4 | 244 |
| Âm tiết đơn (phần lớn là yếu tố Hán Việt) | 1.108 | 496 | 185 | 60 | 515 |
| Biến thể chính tả của từ đã có định nghĩa | 673 | 281 | 110 | 26 | 341 |
| Khác chữ hoa/thường với từ đã có định nghĩa | 358 | 198 | 95 | 40 | 123 |
| Mục rác | 67 | 18 | 16 | 6 | 16 |
| **Tổng** | **48.036** | **9.443** | **2.066** | **344** | **15.996** |

Khoảng 80% mục thiếu không xuất hiện lần nào trong 100.000 câu. Ưu tiên đề xuất:

1. Từ ghép có tần suất ≥ 10, bỏ các tổ hợp tự do như "không có", "có một".
2. Biến thể chính tả (hóa/hoá, bác sỹ/bác sĩ): dẫn về mục đã có, không cần viết định nghĩa mới.
3. Âm tiết đơn thông dụng, rồi đến thành ngữ.
4. Mục rác (`Bản mẫu:...`, `Thành viên:...`, chữ Hán): đề xuất xóa.

Tần suất của từ ghép có thể cao hơn thực tế vì chuỗi âm tiết có thể vắt qua ranh giới từ.

## Nguồn dữ liệu và giấy phép

Độ phủ là số mục thiếu mà nguồn có định nghĩa, trên 48.036 mục.

| Nguồn | Giấy phép | Độ phủ | Nhận xét |
|---|---|---:|---|
| `corpus/data.yaml`, `corpus/underthesea_v170` | Không ghi rõ, xem mục dưới | 0 | Chính là phần định nghĩa đang có |
| `corpus/dictionaries/*`, `corpus/dictionary` | README ghi GPL-3.0 cho mã nguồn | 0 | Chỉ có tên từ |
| `DI_Vietnamese-VFD` | Không ghi rõ | 0 | 905 dòng ca dao, tục ngữ, không có giải nghĩa; 54 mục thiếu xuất hiện trong đó |
| [Wiktionary tiếng Việt](https://vi.wiktionary.org/wiki/Wiktionary:Quyền_tác_giả) (bản trích của [kaikki.org](https://kaikki.org/viwiktionary/rawdata.html)) | CC BY-SA 4.0, GFDL | 15.996 (1.149 trong 2.066 mục có tần suất ≥ 10) | Phải ghi công và chia sẻ tương tự. Có đồng nghĩa ở 3.716 mục từ, trái nghĩa ở 294 mục từ. Nhiều mục là địa danh |
| [Wiktionary tiếng Anh](https://kaikki.org/dictionary/Vietnamese/) | CC BY-SA, GFDL | 5.008 (900 trong 2.066) | Định nghĩa bằng tiếng Anh |
| [Vietnamese WordNet](https://cys.cic.ipn.mx/index.php/CyS/article/view/4352) | Chưa xác minh được | Chưa đo | Chưa tìm thấy bản tải kèm giấy phép rõ ràng |
| [ViCon, ViSim-400](https://www.ims.uni-stuttgart.de/en/research/resources/experiment-data/vnese-sem-datasets/) | CC BY-NC-SA 4.0 | Chưa đo | Cặp đồng nghĩa, trái nghĩa. Cấm dùng thương mại nên không hợp với Apache-2.0 |
| [UTS_WTK](https://huggingface.co/datasets/undertheseanlp/UTS_WTK) | Apache-2.0 | 0 | Chỉ dùng để đếm tần suất |
| Từ điển Hoàng Phê, Nguyễn Như Ý, Soha Tra từ | Có bản quyền | Không đo | Không dùng |

### Nguồn gốc của các định nghĩa đang có

31.331 mục có định nghĩa từ trước không ghi nguồn trong repo. Có dấu hiệu chúng xuất phát từ bộ VCL của VLSP: bộ nhãn `sub_pos` (Na, Nt, Vs, Ap...) và số lượng 42.017 nghĩa gần với khoảng 35.000 từ, 41.700 khái niệm mà tài liệu về VCL công bố. Đây là suy đoán, chưa xác nhận được, và cũng chưa tìm được điều khoản sử dụng của VCL. Cần người bảo trì xác nhận.

## Đợt mẫu 2026.2.0

- 216 mục, 242 nghĩa, trong `corpus/additions_2026_model.yaml`; các mục có tần suất từ 47 trở lên.
- Đã bỏ qua 148 mục cùng khoảng tần suất: tổ hợp tự do ("không có", "của công"), tên riêng viết thường ("hải phòng"), chữ viết tắt ("vđv"), và vài mục cần xem thêm.
- Định nghĩa do mô hình ngôn ngữ viết, chưa được người duyệt. Đã so với Wiktionary tiếng Việt và viết lại các câu quá giống. Không so được với các từ điển có bản quyền.
- Chỉ giữ quan hệ trỏ tới từ có trong từ điển. Vì vậy một số cặp chắc chắn bị bỏ do thiếu mục từ: "bạn trai", "sau khi", "câu trả lời", "nỗi buồn", "hằng năm", "lá thư", "độ tuổi".

Kết quả duyệt (bản 2026.2.1): 68 mục được duyệt, 2 mục bị loại, 65 mục bỏ qua để xem lại sau, 81 mục chưa xem.

## Chạy lại khảo sát

```bash
python extensions/datasets/DI_Vietnamese-UVD/scripts/survey_missing.py UTS_WTK/data/large missing.tsv
```
