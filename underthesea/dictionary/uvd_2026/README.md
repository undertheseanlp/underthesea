# Underthesea Vietnamese Dictionary 2026

Từ điển tiếng Việt đi kèm underthesea, dùng được không cần mạng. Phiên bản nằm trong file [VERSION](VERSION), lịch sử thay đổi trong [CHANGELOG.md](CHANGELOG.md).

## Thống kê

| | Số lượng |
|---|---:|
| Mục từ | 79.365 |
| Mục từ có định nghĩa | 31.545 |
| Định nghĩa | 42.257 |
| Định nghĩa do mô hình viết, chưa duyệt | 158 |
| Định nghĩa có từ đồng nghĩa | 35 |
| Định nghĩa có từ trái nghĩa | 26 |

47.820 mục từ còn lại chưa có định nghĩa.

## Sử dụng

```bash
underthesea dictionary "sáng tạo"
underthesea dictionary --json "sáng tạo"
underthesea dictionary --version
```

```python
from underthesea.dictionary import Dictionary2026

dictionary = Dictionary2026.Instance()
dictionary.lookup("sáng tạo")
dictionary.search("chàm")
```

## Định dạng

`data.jsonl` có một mục từ trên mỗi dòng, sắp xếp theo `word`:

```json
{"word": "cô gái", "sources": ["hongocduc", "underthesea", "wiktionary"], "senses": [{"pos": "N", "sub_pos": "Nt", "definition": "người con gái trẻ tuổi, đã trưởng thành", "example": "một cô gái trẻ"}]}
```

- `sources`: các từ điển có mục từ này.
- `senses`: các định nghĩa, là danh sách rỗng nếu chưa có. Các ví dụ cách nhau bằng ` ~ `.

Mỗi định nghĩa có thể có thêm các trường tùy chọn, chỉ xuất hiện khi có dữ liệu:

- `synonyms`, `antonyms`: danh sách từ đồng nghĩa, trái nghĩa với nghĩa này. Các từ này đều có trong từ điển.
- `origin`: `"model"` nếu định nghĩa do mô hình ngôn ngữ viết và chưa được người duyệt.

## Nguồn

- `hongocduc`, `tudientv`, `wiktionary`: danh sách mục từ tổng hợp trong `extensions/datasets/DI_Vietnamese-UVD`.
- `underthesea`: từ điển có định nghĩa đi kèm underthesea từ trước, và các từ bổ sung trong `additions_2026.yaml`.
- `underthesea-model`: định nghĩa do mô hình ngôn ngữ viết và chưa được người duyệt, trong `additions_2026_model.yaml`. Khi đã duyệt, chuyển từ sang `additions_2026.yaml`.

## Cập nhật

Không sửa trực tiếp `data.jsonl`. Thêm từ vào `extensions/datasets/DI_Vietnamese-UVD/corpus/additions_2026.yaml` (hoặc `additions_2026_model.yaml` nếu do mô hình viết), rồi chạy lệnh dưới đây. Các từ bị loại khi duyệt nằm trong `removed_2026.yaml`.

```bash
python extensions/datasets/DI_Vietnamese-UVD/scripts/build_2026.py
```

Sau đó cập nhật `VERSION`, `CHANGELOG.md` và bảng thống kê. Phiên bản có dạng `2026.MINOR.PATCH`: tăng `MINOR` khi thêm từ, `PATCH` khi sửa nội dung có sẵn.
