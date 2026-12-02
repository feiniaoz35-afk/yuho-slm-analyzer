import re
from dataclasses import dataclass, asdict, field

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover - fallback when pypdf is unavailable
    try:
        from PyPDF2 import PdfReader
    except ImportError:  # pragma: no cover - fallback for minimal environments
        PdfReader = None


@dataclass
class FinancialData:
    年度: str
    営業収益: str = "取得失敗"
    営業利益: str = "取得失敗"
    税引前利益: str = "取得失敗"
    当期純利益: str = "取得失敗"
    総資産: str = "取得失敗"
    純資産: str = "取得失敗"
    自己資本比率: str = "取得失敗"
    ROE: str = "取得失敗"
    営業CF: str = "取得失敗"
    投資CF: str = "取得失敗"
    財務CF: str = "取得失敗"
    PER: str = "取得失敗"
    前年比: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


class AccurateNumericalExtractor:

    # 「主要な経営指標等の推移」表は5期分の数値が横一列に並ぶため、
    # ラベルから改行までの区間を丸ごと捕捉し、最右列（最新期）の数値を採用する
    # 会社ごとにIFRS/日本基準で用語が異なる（例:営業収益/売上収益）ため代替ラベルも試す
    # 各項目が金額(百万円)/比率(％)/倍率(倍)のどれかで整形方法を変える
    PATTERNS = [
        ("営業収益", [
            r"営業収益\s*\(百万円\)([^\n]*)",
            r"営業収益([^\n]*)",
            r"売上収益\s*\(百万円\)([^\n]*)",
            r"売上収益([^\n]*)",
        ], "money"),
        ("営業利益", [r"営業利益\s*\(百万円\)([^\n]*)", r"営業利益([^\n]*)"], "money"),
        ("税引前利益", [r"税引前利益\s*\(百万円\)([^\n]*)", r"税引前利益([^\n]*)"], "money"),
        ("当期純利益", [
            r"当期純利益\s*\(百万円\)([^\n]*)",
            r"当期純利益([^\n]*)",
            r"当期利益\s*\(百万円\)([^\n]*)",
            r"当期利益([^\n]*)",
        ], "money"),
        ("総資産", [r"総資産\s*\(百万円\)([^\n]*)", r"資産合計([^\n]*)", r"総資産([^\n]*)"], "money"),
        ("純資産", [
            r"持分\s*\(百万円\)([^\n]*)",
            r"純資産\s*\(百万円\)([^\n]*)",
            r"純資産([^\n]*)",
        ], "money"),
        ("自己資本比率", [
            r"自己資本比率\s*\(％\)([^\n]*)",
            r"持分比率\s*\(％\)([^\n]*)",
            r"自己資本比率([^\n]*)",
        ], "percent"),
        ("ROE", [r"自己資本利益率\s*\(％\)([^\n]*)", r"ROE([^\n]*)", r"利益率([^\n]*)"], "percent"),
        ("営業CF", [
            r"営業活動[\s\S]{0,10}?キャッシュ・フロー\s*\(百万円\)([^\n]*)",
            r"営業活動によるキャッシュ・フロー([^\n]*)",
        ], "money"),
        ("投資CF", [
            r"投資活動[\s\S]{0,10}?キャッシュ・フロー\s*\(百万円\)([^\n]*)",
            r"投資活動によるキャッシュ・フロー([^\n]*)",
        ], "money"),
        ("財務CF", [
            r"財務活動[\s\S]{0,10}?キャッシュ・フロー\s*\(百万円\)([^\n]*)",
            r"財務活動によるキャッシュ・フロー([^\n]*)",
        ], "money"),
        ("PER", [r"株価収益率\s*\(倍\)([^\n]*)"], "ratio"),
    ]

    def extract_2025_data(self, pdf_path):
        text = self._get_consolidated_table_text(pdf_path)
        data = FinancialData("2025年3月期")

        for key, pattern_list, kind in self.PATTERNS:
            for pattern in pattern_list:
                match = re.search(pattern, text)
                if match:
                    latest, previous = self._last_two_numbers(match.group(1))
                    if latest is not None:
                        setattr(data, key, self._format_value(latest, kind))
                        trend = self._format_trend(latest, previous, kind)
                        if trend is not None:
                            data.前年比[key] = trend
                        break

        return data

    def _get_consolidated_table_text(self, pdf_path):
        """連結経営指標等の表部分だけを返す（単体側の数値誤取得を防ぐため）。"""
        text = self._extract_text(pdf_path)
        # 有報は必ず「連結経営指標等」の後に「提出会社(単体)の経営指標等」が続く。
        # 単体側にしか出てこないラベル（例:当期純利益 vs 連結側の当期利益）に
        # 誤ってマッチしないよう、単体セクションの見出し以降は検索対象から除く
        for boundary in ("提出会社の経営指標等", "個別経営指標等"):
            idx = text.find(boundary)
            if idx != -1:
                return text[:idx]
        return text

    def _last_two_numbers(self, segment):
        # PDFによっては「△ 941,966」のように符号と数字の間に空白が入ることがあるため許容する
        nums = re.findall(r"[△▲]?\s*[\d,]+(?:\.\d+)?", segment)
        nums = [n.replace("△", "-").replace("▲", "-").replace(" ", "") for n in nums]
        if not nums:
            return None, None
        if len(nums) == 1:
            return nums[0], None
        return nums[-1], nums[-2]

    def _format_value(self, raw_str, kind):
        """LLMに単位換算の計算をさせず取り違えを防ぐため、抽出段階で読みやすい表記に整形する。"""
        if not raw_str:
            return "取得失敗"

        clean = re.sub(r"[^\d.\-]", "", raw_str)
        try:
            val_float = float(clean)
        except ValueError:
            return "取得失敗"

        if kind == "percent":
            return f"{val_float:.1f}%"
        if kind == "ratio":
            return f"{val_float:.1f}倍"

        # 表の単位は「百万円」: 1兆円=1,000,000百万円, 1億円=100百万円
        val_int = int(val_float)
        prefix = "▲" if val_int < 0 else ""
        abs_v = abs(val_int)
        cho, oku = abs_v // 1_000_000, (abs_v % 1_000_000) // 100
        if cho > 0:
            return f"{prefix}{cho}兆{oku:04d}億円"
        return f"{prefix}{oku}億円"

    def _format_trend(self, latest_raw, previous_raw, kind):
        """前年との比較をこちらで計算し、LLMには計算させず結論だけ渡す。"""
        if previous_raw is None:
            return None
        try:
            latest = float(re.sub(r"[^\d.\-]", "", latest_raw))
            previous = float(re.sub(r"[^\d.\-]", "", previous_raw))
        except ValueError:
            return None

        # 符号の解釈をLLMに委ねると「マイナスなのに増加」のような誤りが起きるため、
        # 「増加/減少」の単語自体をここで確定させて渡す
        if kind == "percent":
            diff = latest - previous
            sign = "+" if diff >= 0 else ""
            direction = "上昇" if diff >= 0 else "低下"
            return f"前年比{sign}{diff:.1f}pt（{direction}）"

        if previous == 0:
            return None
        change = (latest - previous) / abs(previous) * 100
        sign = "+" if change >= 0 else ""
        direction = "増加" if change >= 0 else "減少"
        return f"前年比{sign}{change:.1f}%（{direction}）"

    def _extract_text(self, pdf_path):
        if PdfReader is None:
            return ""

        reader = PdfReader(pdf_path)
        chunks = []

        for page in reader.pages[:10]:
            text = page.extract_text() or ""
            if text:
                chunks.append(text)

        return "\n".join(chunks)
