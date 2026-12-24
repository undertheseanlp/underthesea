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

    def test_no_keywords(self):
        for text in ["", "   ", "123 456.", "!!!"]:
            self.assertEqual([], extract_keywords(text))
