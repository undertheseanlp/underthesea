# Underthesea Vietnamese Dictionary 2026

Từ điển tiếng Việt đi kèm underthesea, dùng được không cần mạng. Phiên bản nằm trong file [VERSION](VERSION), lịch sử thay đổi trong [CHANGELOG.md](CHANGELOG.md).

## Thống kê

| | Số lượng |
|---|---:|
| Mục từ | 79.367 |
| Mục từ có định nghĩa | 31.331 |
| Định nghĩa | 42.017 |

48.036 mục từ còn lại chưa có định nghĩa.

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

`data.jsonl` có một mục từ trên mỗi dòng, sắp xếp theo `word` (theo thứ tự code point, vì `lookup` tra nhị phân trên file này):

```json
{"word": "cô gái", "sources": ["hongocduc", "underthesea", "wiktionary"], "senses": [{"pos": "N", "sub_pos": "Nt", "definition": "người con gái trẻ tuổi, đã trưởng thành", "example": "một cô gái trẻ"}]}
```

- `sources`: các từ điển có mục từ này.
- `senses`: các định nghĩa, là danh sách rỗng nếu chưa có. Các ví dụ cách nhau bằng ` ~ `.

## Nguồn

- `hongocduc`, `tudientv`, `wiktionary`: danh sách mục từ tổng hợp trong `extensions/datasets/DI_Vietnamese-UVD`.
- `underthesea`: từ điển có định nghĩa đi kèm underthesea từ trước, và các từ bổ sung trong `additions_2026.yaml`.

## Cập nhật

Không sửa trực tiếp `data.jsonl`. Thêm từ vào `extensions/datasets/DI_Vietnamese-UVD/corpus/additions_2026.yaml`, rồi chạy:

```bash
python extensions/datasets/DI_Vietnamese-UVD/scripts/build_2026.py
```

Sau đó cập nhật `VERSION`, `CHANGELOG.md` và bảng thống kê. Phiên bản có dạng `2026.MINOR.PATCH`: tăng `MINOR` khi thêm từ, `PATCH` khi sửa nội dung có sẵn.
