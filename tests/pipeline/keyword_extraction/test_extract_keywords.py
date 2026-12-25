import os
import tempfile
from unittest import TestCase

from underthesea import extract_keywords

# Example from GH-599
FOOTBALL = (
    "Bóng đá là môn thể thao đồng đội được chơi giữa hai đội với nhau, mỗi đội có 11 cầu thủ trên sân. "
    "Trò chơi này dùng một quả bóng và thường được chơi trên sân cỏ hình chữ nhật với hai khung thành ở hai đầu sân. "
    "Mục tiêu của trò chơi là ghi điểm bằng cách đưa bóng vào khung thành của đội đối địch. "
    "Ngoại trừ thủ môn, các cầu thủ khác đều không được cố ý dùng tay hoặc cánh tay để chơi bóng. "
    "Đội chiến thắng là đội ghi được nhiều bàn thắng hơn khi kết thúc trận đấu."
)
AI = (
    "Trí tuệ nhân tạo đang thay đổi thế giới. Nhiều công ty ở Việt Nam đầu tư vào trí tuệ nhân tạo. "
    "Các công ty tại Việt Nam cần kỹ sư."
)


class TestExtractKeywords(TestCase):
    def test_issue_599(self):
        actual = extract_keywords(FOOTBALL, top_k=5)
        self.assertEqual(5, len(actual))
        self.assertLessEqual({"bóng", "đội", "cầu thủ", "khung thành"}, set(actual))

    def test_repeated_phrase(self):
        actual = extract_keywords(AI)
        self.assertEqual("trí tuệ nhân tạo", actual[0].lower())
        # Words of a phrase are not repeated as keywords
        self.assertNotIn("nhân tạo", actual)
        self.assertIn("Việt Nam", actual)

    def test_casing(self):
        text = "Ngân hàng Nhà nước công bố lãi suất. Theo Ngân hàng Nhà nước, lãi suất giảm."
        actual = extract_keywords(text)
        self.assertIn("Ngân hàng Nhà nước", actual)
        self.assertIn("lãi suất", actual)

    def test_return_scores(self):
        actual = extract_keywords(FOOTBALL, return_scores=True)
        scores = [score for _, score in actual]
        self.assertEqual(sorted(scores, reverse=True), scores)
        self.assertEqual(extract_keywords(FOOTBALL), [keyword for keyword, _ in actual])

    def test_top_k(self):
        everything = extract_keywords(FOOTBALL, top_k=None)
        self.assertGreater(len(everything), 10)
        self.assertEqual(everything[:3], extract_keywords(FOOTBALL, top_k=3))
        self.assertEqual([], extract_keywords(FOOTBALL, top_k=0))
        with self.assertRaises(ValueError):
            extract_keywords(FOOTBALL, top_k=-1)

    def extract_with_idf(self, content, text):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "idf.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return extract_keywords(text, idf_path=path, return_scores=True)

    def test_common_words_rank_lower(self):
        # Both words appear once and have two syllables
        actual = extract_keywords("Công ty mua cổ phiếu.")
        self.assertEqual(["cổ phiếu", "công ty"], actual)

    def test_custom_idf(self):
        text = "Công ty mua cổ phiếu."
        # Tab or space separated, as in jieba
        actual = self.extract_with_idf("công ty\t9\n\ncổ phiếu 1\n", text)
        self.assertEqual(["công ty", "cổ phiếu"], [keyword for keyword, _ in actual])
        # Unknown words get the median IDF
        actual = dict(self.extract_with_idf("a 1\nb 4\nc 9\ncông ty 4\n", text))
        self.assertEqual(actual["công ty"], actual["cổ phiếu"])

    def test_invalid_idf(self):
        for content in ["", "công\n", "công ty\n", "công ty nan\n", "công ty -1\n"]:
            with self.assertRaises(ValueError):
                self.extract_with_idf(content, "Công ty")

    def test_no_keywords(self):
        for text in ["", "   ", "123 456.", "!!!"]:
            self.assertEqual([], extract_keywords(text))
