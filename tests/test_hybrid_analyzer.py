import os
import unittest

from src.rag_analyzer import HybridAnalyzer


class HybridAnalyzerTests(unittest.TestCase):
    def test_prepare_and_analyze_with_pdf(self):
        pdf_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "トヨタ_2025_03_有価証券報告書.pdf",
        )

        analyzer = HybridAnalyzer(pdf_path)
        analyzer.prepare()
        answer = analyzer.analyze("営業収益は？")

        self.assertIsInstance(answer, str)
        self.assertTrue(len(answer) > 0)

    def test_returns_sales_profit_for_honda_pdf(self):
        pdf_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "ホンダ__2025_03_有報.pdf",
        )

        analyzer = HybridAnalyzer(pdf_path)
        analyzer.prepare()
        answer = analyzer.analyze("この会社の営業利益はいくら？")

        self.assertIn("営業利益", answer)
        self.assertNotIn("PDFの内容を簡易抽出しました", answer)


if __name__ == "__main__":
    unittest.main()
