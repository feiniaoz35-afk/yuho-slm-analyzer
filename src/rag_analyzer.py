import json
import os
import re
import sys

from langchain_core.embeddings import Embeddings

CURRENT_DIR = os.path.dirname(__file__)
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from extractor import AccurateNumericalExtractor

# 有報は主要な財務諸表・注記がこの範囲に収まることが多く、
# 全ページ埋め込みはCPU側のコスト増に見合わないための妥協値
MAX_RAG_PAGES = 120
# 日本語ネイティブSBERT（sonoisa等）はインストール済みtransformersのバージョンだと
# tokenizerが「Unrecognized processing class」で読み込めなかったため、
# 標準的なXLM-Rトークナイザで安定して動くmultilingual-e5系を採用
RAG_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
RAG_TOP_K = 4

# transformers+bitsandbytesの4bit量子化はCUDA必須で、この開発機にGPUがないため、
# ローカルOllamaサーバー経由でllama3.2:3b(GGUF量子化)をCPU推論する方式に切り替え
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:3b")


class _E5Embeddings(Embeddings):
    """multilingual-e5系はquery/passageの接頭辞を付けないと検索精度が落ちるための薄いラッパー。

    langchainのFAISSはembedding_functionがEmbeddings ABCのサブクラスであることを
    期待するため、明示的に継承する（そうしないとembed_queryが正しく呼ばれない）。
    """

    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts):
        prefixed = [f"passage: {t}" for t in texts]
        return self.model.encode(prefixed, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        embedding = self.model.encode(f"query: {text}", normalize_embeddings=True)
        return embedding.tolist()


class HybridAnalyzer:

    def __init__(self, pdf_path):

        self.pdf_path = pdf_path
        self.full_text = ""
        self.vectorstore = None
        self.numerical_data = None
        self.use_fallback = False
        self.fallback_error = None
        self.llm_ready = False
        self.model_error = None
        self.model_id = OLLAMA_MODEL
        self.last_sources = []
        self.rag_error = None


    def prepare(self):
        self.use_fallback = False
        self.fallback_error = None
        self.llm_ready = False
        self.model_error = None
        self.vectorstore = None
        self.last_sources = []
        self.rag_error = None

        extractor = AccurateNumericalExtractor()
        self.numerical_data = extractor.extract_2025_data(self.pdf_path)
        table_text = extractor._get_consolidated_table_text(self.pdf_path)

        try:
            from pypdf import PdfReader
        except ImportError:  # pragma: no cover - fallback when pypdf is absent
            PdfReader = None

        pages_text = []
        if PdfReader is not None:
            reader = PdfReader(self.pdf_path)
            for page_no, page in enumerate(reader.pages[:MAX_RAG_PAGES], start=1):
                text = page.extract_text() or ""
                if text:
                    pages_text.append((page_no, text))
                    self.full_text += text
        else:
            self.full_text = ""

        self._build_vectorstore(pages_text)

        try:
            import httpx

            resp = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5)
            resp.raise_for_status()
            available = [m.get("name", "") for m in resp.json().get("models", [])]
            if OLLAMA_MODEL not in available:
                raise RuntimeError(
                    f"Ollamaに{OLLAMA_MODEL}が見つかりません。`ollama pull {OLLAMA_MODEL}`を実行してください。"
                )
            self.llm_ready = True
        except Exception as exc:  # pragma: no cover - fallback when Ollama unavailable
            self.use_fallback = True
            self.fallback_error = str(exc)
            self.model_error = str(exc)
            self.llm_ready = False

        if self.llm_ready:
            self._fill_missing_fields_via_llm(table_text)

    def _fill_missing_fields_via_llm(self, table_text):
        """正規表現で見つからなかった項目だけ、LLMに『どの行が該当するか』を判定させる。

        数値そのものはLLMに書かせない。LLMが指し示した行が元テキストに実在するか
        検証してから、既存の決定論的な数値パーサに渡す（LLMが数値を捏造しても
        採用されないようにするための安全策）。
        """
        field_kinds = {label: kind for label, _, kind in AccurateNumericalExtractor.PATTERNS}
        missing = [k for k in field_kinds if getattr(self.numerical_data, k) == "取得失敗"]
        if not missing or not table_text:
            return

        system_prompt = (
            "あなたは日本企業の有価証券報告書の「主要な経営指標等の推移」表を読む"
            "専門家です。数値を計算したり書き写したりする必要はありません。"
            "指定された各指標について、以下の表形式テキストの中から該当する1行だけを"
            "探し、その行をテキスト中の表記のまま一字一句正確にコピーしてください。"
            "表全体や複数行をまとめて返さないでください。"
            "該当する行が無ければ、無理に別の行を選ばずnullにしてください。\n"
            "出力は必ず次のJSON形式のみとし、キーは指定された指標名をそのまま"
            "使ってください。それ以外の説明文やキーは一切書かないでください。\n"
            "出力例（指標名が「営業利益」「PER」の場合）:\n"
            '{"営業利益": "営業利益 (百万円) 660,208 871,232 780,769 1,381,977 1,213,486", "PER": null}'
        )
        user_prompt = (
            "探してほしい指標: " + "、".join(missing) + "\n\n"
            "表形式テキスト:\n" + table_text[:6000]
        )

        try:
            raw = self._llm_chat(system_prompt, user_prompt, num_predict=300)
            mapping = json.loads(self._extract_json_object(raw))
        except Exception as exc:  # pragma: no cover - LLM応答が壊れている場合は諦める
            self.model_error = str(exc)
            return

        # 既に正規表現で正しく取れている他項目の値。LLMが違う指標の行を取り違えて
        # 同じ値を返してきた場合に検知するための参照セット（例: 営業利益に営業収益の
        # 行を誤って割り当てても数値上は「もっともらしく」見えてしまうため）
        existing_values = {
            getattr(self.numerical_data, k) for k in field_kinds if k not in missing
        }

        extractor = AccurateNumericalExtractor()
        for label, line in mapping.items():
            if label not in missing or not isinstance(line, str) or not line:
                continue
            if line not in table_text:
                continue  # LLMが行を捏造していないかを元テキストとの一致で検証
            latest, previous = extractor._last_two_numbers(line)
            if latest is None:
                continue
            kind = field_kinds[label]
            formatted = extractor._format_value(latest, kind)
            if formatted in existing_values:
                continue  # 既存の別指標と同値＝行の取り違えの疑いが強いため採用しない
            setattr(self.numerical_data, label, formatted)
            trend = extractor._format_trend(latest, previous, kind)
            if trend is not None:
                self.numerical_data.前年比[label] = trend

    def _extract_json_object(self, text):
        """LLM応答からJSONオブジェクト部分だけを抜き出す（前後に余計な文章が付くことがあるため）。"""
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError("LLM応答にJSONが見つかりません")
        return match.group(0)

    def _build_vectorstore(self, pages_text):
        """有報テキストをチャンク分割・埋め込みしFAISSに載せる（自己grounding用RAG）。"""
        if not pages_text:
            return

        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_core.documents import Document
            from langchain_community.vectorstores import FAISS

            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
            docs = []
            for page_no, text in pages_text:
                for chunk in splitter.split_text(text):
                    docs.append(
                        Document(
                            page_content=f"[p.{page_no}] {chunk}",
                            metadata={"page": page_no},
                        )
                    )

            if not docs:
                return

            embeddings = _E5Embeddings(RAG_EMBEDDING_MODEL)
            self.vectorstore = FAISS.from_documents(docs, embeddings)
        except Exception as exc:  # pragma: no cover - fallback when RAG deps/model unavailable
            self.vectorstore = None
            self.rag_error = str(exc)

    def _retrieve_context(self, query):
        """質問に関連するチャンクをFAISSから検索。失敗時は先頭テキストへ後退。"""
        if self.vectorstore is not None:
            try:
                results = self.vectorstore.similarity_search(query, k=RAG_TOP_K)
                if results:
                    sources = [
                        {"page": doc.metadata.get("page"), "text": doc.page_content}
                        for doc in results
                    ]
                    context = "\n\n".join(doc.page_content for doc in results)
                    return context, sources
            except Exception:
                pass

        return self.full_text[:4000], []

    def analyze(self, query):
        context, sources = self._retrieve_context(query)
        self.last_sources = sources

        if self.use_fallback or not self.llm_ready:
            return self._fallback_answer(query, context)

        system_prompt = (
            "あなたは日本企業の有価証券報告書を分析する金融アナリストです。"
            "「数値データ」は正規表現で抽出済みの信頼できる連結ベースの数値です。"
            "質問の項目が数値データに存在する場合は、参考文書に別の期や単体決算の"
            "数値が混じっていても数値データの値を優先し、必ず具体的な数値で回答して"
            "ください（情報なしとは言わないでください）。"
            "数値データに存在しない項目についてのみ参考文書を根拠に回答し、"
            "参考文書にも記載がない場合にのみ「情報なし」と答えてください。"
            "「営業利益」（本業の利益）と「営業収益」「売上収益」（売上高）は"
            "全く別の指標なので、質問がどちらを聞いているか必ず区別し、"
            "数値データの該当するキー（営業利益 または 営業収益）の値だけを使ってください。"
            "数値データの金額は既に兆・億円単位に変換済みの文字列です。"
            "自分で桁数の計算や単位換算をせず、その文字列をそのまま引用してください。"
            "数値データには「前年比」（各指標の前期からの変化率・変化幅）も含まれており、"
            "これも計算済みなので自分で計算し直さないでください。"
            "質問が「良いか悪いか」「評価して」など定性的な判断を求めている場合は、"
            "前年比の増減方向（改善/悪化）と、以下の一般的な目安に基づいて簡潔にコメントして"
            "ください。断定的な評価ではなく、あくまで一般的な目安との比較として述べてください。"
            "・ROE(自己資本利益率): 8%程度以上が資本効率の目安とされることが多い"
            "・自己資本比率: 40%程度以上が財務健全性の目安とされることが多い"
            "・売上高・各種利益: 前年比が増加なら改善傾向、減少なら悪化傾向として言及する"
            "・PER: 単独では割高/割安を判断できないため、前年比の変化のみ言及する"
            "業種や会社の状況によって適切な水準は異なる旨も必要に応じて簡潔に添えてください。"
        )
        user_prompt = f"""数値データ
{json.dumps(self.numerical_data.to_dict(), ensure_ascii=False)}

参考文書
{context}

質問
{query}"""

        try:
            import httpx

            resp = httpx.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": OLLAMA_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    # Ollamaのデフォルトnum_ctx(2048)だとRAG文脈+数値データで超過し、
                    # プロンプト前半(指示文)が黙って切り捨てられることがあるため明示的に拡大。
                    # repeat_penalty/repeat_last_nは低温度時の反復ループを抑えるための設定
                    "options": {
                        "temperature": 0.2,
                        "num_predict": 900,
                        "num_ctx": 8192,
                        "repeat_penalty": 1.3,
                        "repeat_last_n": 256,
                    },
                },
                timeout=240,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            return self._truncate_repetition(content)
        except Exception as exc:  # pragma: no cover - fallback when Ollama call fails
            self.model_error = str(exc)
            return self._fallback_answer(query, context)

    # レポート生成時にRAGへ投げる観点。質問なしでも網羅的に根拠を集めるための固定クエリ
    REPORT_QUERIES = [
        "業績のポイント 経営成績の分析",
        "財政状態 自己資本 財務健全性",
        "キャッシュ・フローの状況",
    ]

    # 事業リスク・経営方針など、数値以外の記述部分を要約するためのクエリ
    NARRATIVE_QUERIES = [
        "事業等のリスク",
        "経営方針 経営環境 対処すべき課題",
    ]

    # 観点別に集めたRAGチャンクの上限。3Bモデルが長すぎる文脈で指示を見失わないための上限
    REPORT_MAX_CHUNKS = 10
    NARRATIVE_MAX_CHUNKS = 8

    def _collect_sources(self, queries, max_chunks):
        merged = []
        seen = set()
        for q in queries:
            _, sources = self._retrieve_context(q)
            for src in sources:
                key = (src["page"], src["text"])
                if key not in seen:
                    seen.add(key)
                    merged.append(src)
        return merged[:max_chunks]

    def _generate_narrative_summary(self):
        """事業リスク・経営方針など、数値以外の記述部分をRAG+LLMで要約する。

        数値の評価と違い「与えられた抜粋を要約するだけ」のタスクなので、
        参考文書（RAG文脈）をそのまま使う（数値セクションと違い事実の創作元が
        限定されているため、概要/総合評価より安全）。
        """
        sources = self._collect_sources(self.NARRATIVE_QUERIES, self.NARRATIVE_MAX_CHUNKS)
        if not sources:
            return "該当する記述が見つかりませんでした。", []

        context = "\n\n".join(src["text"] for src in sources)

        if self.use_fallback or not self.llm_ready:
            preview = context[:600].replace("\n", " ")
            return f"（AI未使用のため原文抜粋）{preview}", sources

        system_prompt = (
            "あなたは有価証券報告書の「事業等のリスク」「経営方針」セクションを"
            "要約するアシスタントです。以下の抜粋だけを根拠にしてください。"
            "抜粋に無い会社名・数値・事業内容を作り出さないでください。"
            "抜粋に書かれていないことは書かないでください。"
        )
        user_prompt = (
            "有報からの抜粋:\n" + context + "\n\n"
            "上記を3〜5文程度で要約してください。文は必ず最後まで完結させてください。"
        )

        try:
            summary = self._llm_chat(system_prompt, user_prompt, num_predict=700)
        except Exception as exc:  # pragma: no cover - fallback when Ollama call fails
            self.model_error = str(exc)
            preview = context[:600].replace("\n", " ")
            return f"（AI要約に失敗・原文抜粋）{preview}", sources

        return self._fix_language(summary), sources

    def generate_report(self):
        """質問なしでPDF全体から投資家向けの総合分析レポートを自動生成する。

        数値を含むセクション（収益性・財務健全性・資本効率・キャッシュフロー）は
        AIに文章化させずPythonで機械的に組み立てる。AIには「概要」「総合評価」という
        数値を地の文で語らせない箇所だけを、数値データのみを根拠に書かせる
        （参考文書を渡すと、そこから存在しない事業内容などを作文してしまうことが
        あったため、この2セクションではRAG文脈を与えない）。事業リスク・経営方針の
        要約だけは「与えられた抜粋の要約」なのでRAG文脈を使う。
        """
        report_sources = self._collect_sources(self.REPORT_QUERIES, self.REPORT_MAX_CHUNKS)
        narrative_summary, narrative_sources = self._generate_narrative_summary()

        all_sources = list(report_sources)
        seen_keys = {(s["page"], s["text"]) for s in report_sources}
        for src in narrative_sources:
            key = (src["page"], src["text"])
            if key not in seen_keys:
                seen_keys.add(key)
                all_sources.append(src)
        self.last_sources = all_sources

        metrics_markdown = self._render_metrics_markdown()

        if self.use_fallback or not self.llm_ready:
            return self._fallback_report(narrative_summary)

        numerical_json = json.dumps(self.numerical_data.to_dict(), ensure_ascii=False)
        common_rule = (
            "あなたは日本企業の有価証券報告書を分析する金融アナリストです。"
            "以下の「数値データ」だけを根拠にしてください。数値データに無い会社名・"
            "事業内容・セグメント名・出来事などは一切書かないでください（存在しない"
            "情報を書くと重大な誤りになります）。数値は与えられた文字列をそのまま使い、"
            "自分で計算や単位換算をしないでください。\n"
            "前年比には既に「増加」「減少」「上昇」「低下」のいずれかが明記されています。"
            "禁止事項: 前年比に「減少」「低下」と書かれている指標に対して「増加」「向上」"
            "「改善」「上昇」「拡大」等の言葉を使うことは厳禁です。逆に「増加」「上昇」と"
            "書かれている指標に「減少」「悪化」「低下」等を使うことも厳禁です。\n"
            "良い例: 前年比-19.8%（減少）の税引前利益について「税引前利益は前年から"
            "減少しました」と書く。\n"
            "悪い例（禁止）: 同じデータについて「税引前利益は増加しました」と書く。\n"
            "禁止事項: 「1000億円以下」のような、数値データにもこの指示にも無い独自の"
            "比較基準や、文中に登場しない過去平均・業界平均との比較を作り出さないで"
            "ください。「高い/低い」という評価は、必ずこのプロンプト中で示した目安"
            "（ROE 8%、自己資本比率40%）とだけ比較して判断し、それ以外の基準を"
            "自分で作らないでください。\n"
            "指標名は数値データのキーにある名称（営業収益・営業利益・税引前利益・"
            "当期純利益・総資産・純資産・自己資本比率・ROE・営業CF・投資CF・財務CF・"
            "PER）だけを使ってください。「経常利益」「税引後利益」など数値データに"
            "存在しない別の会計用語に言い換えないでください。\n"
            "出力は日本語の標準的な漢字・仮名のみを使い、中国語の簡体字（例: 纯,资产,"
            "营业,财务,减少 等）を一切使わないでください。\n\n"
            "数値データ\n" + numerical_json
        )

        eval_skeleton = self._render_evaluation_skeleton()

        try:
            overview = self._llm_chat(
                common_rule,
                "上記の数値データだけを根拠に、2〜3文程度で全体像を簡潔に紹介してください。"
                "具体的な数値をいくつか含めてください。文は必ず最後まで完結させて"
                "ください。ここでは数値を淡々と紹介するだけにし、「高い」「低い」「良好」"
                "「不調」「維持」などの評価・判断は一切書かないでください（評価は別セクションで"
                "行うため、ここに含めると閾値と矛盾する評価をしてしまうことがあります）。"
                "「平均」「業界」「市場全体」など、数値データに含まれない比較対象にも"
                "言及しないでください。",
                num_predict=400,
            )
            evaluation_comment = self._llm_chat(
                common_rule,
                "以下はこの会社の前年比の要約です（Pythonで機械的に算出済みの事実です。"
                "書き換えたり否定したりしないでください）。\n" + eval_skeleton + "\n\n"
                "この要約に、1〜2文だけ簡単な補足コメントを追加してください。新しい"
                "数値や比較基準を作らず、上記の事実だけをもとにしてください。",
                num_predict=250,
            )
        except Exception as exc:  # pragma: no cover - fallback when Ollama call fails
            self.model_error = str(exc)
            return self._fallback_report(narrative_summary)

        overview = self._clean_llm_text(overview)
        evaluation_comment = self._clean_llm_text(evaluation_comment)
        evaluation = f"{eval_skeleton}{evaluation_comment}"

        return (
            f"## 概要\n\n{overview}\n\n{metrics_markdown}\n\n"
            f"## 事業リスク・経営方針の要約\n\n{narrative_summary}\n\n"
            f"## 総合評価\n\n{evaluation}"
        )

    def _render_evaluation_skeleton(self):
        """総合評価の事実部分をPythonで機械的に組み立てる（言い回し自体を保証するため）。"""
        data = self.numerical_data

        def _magnitude(trend):
            m = re.search(r"([+-]?\d+\.?\d*)(%|pt)", trend or "")
            return float(m.group(1)) if m else None

        trends = {k: v for k, v in data.前年比.items() if _magnitude(v) is not None}
        lines = []
        if trends:
            best = max(trends.items(), key=lambda kv: _magnitude(kv[1]))
            worst = min(trends.items(), key=lambda kv: _magnitude(kv[1]))
            lines.append(
                f"前年比で最も大きく増加/上昇したのは{best[0]}（{best[1]}）、"
                f"最も大きく減少/低下したのは{worst[0]}（{worst[1]}）です。"
            )
        try:
            roe = float(re.sub(r"[^\d.\-]", "", data.ROE))
            side = "上回って" if roe >= 8 else "下回って"
            lines.append(f"ROEは{data.ROE}で、一般的な目安である8%を{side}います。")
        except ValueError:
            pass
        try:
            ratio = float(re.sub(r"[^\d.\-]", "", data.自己資本比率))
            side = "上回って" if ratio >= 40 else "下回って"
            lines.append(f"自己資本比率は{data.自己資本比率}で、一般的な目安である40%を{side}います。")
        except ValueError:
            pass
        return "".join(lines)

    # 「高い/低い」は絶対水準の説明にも使われ誤検知しやすいため、比較を示す語に絞る
    _UP_WORDS = ("増加", "向上", "改善", "上昇", "拡大", "伸び", "増収", "増益", "上回", "回復")
    _DOWN_WORDS = ("減少", "悪化", "低下", "下落", "縮小", "減収", "減益", "下回")

    # 数値データのキーに存在しない会計用語。出てきたら別指標との取り違えの疑いが強い
    _FORBIDDEN_TERMS = ("経常利益", "税引後利益", "純利益率", "営業利益率")

    # 数値データに一度もマイナス値（▲）が無いのにこれらの語が出てきたら、
    # 「赤字から黒字転換」のような架空の物語を作り出している可能性が高い
    _LOSS_NARRATIVE_WORDS = ("損失", "赤字", "黒字化", "黒字転換", "逆転")

    # 数値データには「平均」「業界」等の比較対象は一切含まれないため、
    # これらの語が出てきたら独自の比較基準を作り出している可能性が高い
    _FABRICATED_COMPARISON_WORDS = ("平均", "業界", "市場全体", "同業他社", "競合")

    # 文中の金額表記が数値データの値と一致するかを機械的に照合するためのパターン。
    # 個別の語をブロックリスト化するのは追いつかない（例:架空の金額を英語ラベル付きで
    # 挿入する等）ため、金額そのものの正誤を汎用的にチェックする
    _AMOUNT_PATTERN = re.compile(r"(?:\d+兆)?\d{1,4}億円")

    def _known_amounts(self):
        """numerical_dataに実在する金額表記の集合（▲符号は除いた数字部分）。"""
        data = self.numerical_data
        money_fields = (
            "営業収益", "営業利益", "税引前利益", "当期純利益",
            "総資産", "純資産", "営業CF", "投資CF", "財務CF",
        )
        known = set()
        for f in money_fields:
            match = self._AMOUNT_PATTERN.search(getattr(data, f, ""))
            if match:
                known.add(match.group(0))
        return known

    # Qwen等の中国語学習データ比率が高いモデルで、日本語のつもりで簡体字・繁体字が
    # 混入することがあるため機械的に日本語の字体へ置換する（情報を削らず直す）
    _ZH_TO_JA = {
        "纯": "純", "资": "資", "产": "産", "营": "営", "财": "財",
        "务": "務", "减": "減", "净": "純", "现": "現", "达": "達",
        "总": "総", "经": "経", "业": "業", "环": "環",
        # 繁体字（日本の字体と異なるもの）
        "戰": "戦", "體": "体", "變": "変", "壓": "圧", "對": "対",
        "當": "当", "險": "険", "爭": "争", "關": "関", "來": "来",
        "說": "説", "營": "営",
    }

    # 日本語では絶対に使われない字（簡体字・繁体字のみに存在）。この字が複数種類
    # 出てくる文は、カナ比率のチェックをすり抜けても中国語文法の疑いが強い
    _CHINESE_ONLY_MARKERS = set("纯资产营财务减净现达总经业环戰體變壓對當險爭關來說們群組進營")

    # 日本語の文には必ずひらがな・カタカナが混じる。カナ比率が極端に低い文は
    # 個々の字だけでなく文全体が中国語の語彙・文法になっている疑いが強いため、
    # 字の置換ではなく文ごと削除する（字体を直すだけでは意味が中国語のままになる）
    _KANA_PATTERN = re.compile(r"[぀-ゟ゠-ヿ]")
    _CJK_PATTERN = re.compile(r"[一-鿿぀-ゟ゠-ヿ]")

    def _looks_like_chinese(self, sentence):
        cjk_chars = self._CJK_PATTERN.findall(sentence)
        if len(cjk_chars) < 10:
            return False  # 短すぎる文は誤検知しやすいので判定しない

        marker_hits = sum(1 for c in sentence if c in self._CHINESE_ONLY_MARKERS)
        if marker_hits >= 2:
            # カタカナ語（テロ等）でカナ比率だけでは検知できない中国語文法の文を捕捉
            return True

        kana_chars = self._KANA_PATTERN.findall(sentence)
        return (len(kana_chars) / len(cjk_chars)) < 0.05

    def _has_any_negative_value(self):
        """利益系の指標のどれかに▲（マイナス＝赤字）が付いているか。

        投資CF・財務CFは健全な会社でもマイナスが普通なので対象に含めない
        （含めると「投資CFがマイナス」だけで赤字企業と誤判定してしまう）。
        """
        data = self.numerical_data
        profit_fields = ("営業収益", "営業利益", "税引前利益", "当期純利益")
        return any("▲" in getattr(data, f, "") for f in profit_fields)

    def _fix_language(self, text):
        """言語面だけの後処理（文全体が中国語の文を削除→残った文の簡体字/繁体字を置換）。

        判定(_looks_like_chinese)は中国語専用の字の出現を見るため、先に字を
        置換してしまうと判定材料が消えてしまう。必ず判定→削除→置換の順で行う。
        事業リスク等の記述要約のように「損失」等の語が正当に出てくる文脈でも
        安全に使えるよう、数値系のチェック（_clean_llm_textの矛盾/捏造検知）とは分離する。
        """
        sentences = re.split(r"(?<=。)", text)
        kept = [s for s in sentences if not self._looks_like_chinese(s)]
        cleaned = "".join(kept).strip()
        for zh, ja in self._ZH_TO_JA.items():
            cleaned = cleaned.replace(zh, ja)
        return cleaned

    def _clean_llm_text(self, text):
        """数値系LLM出力向けの後処理（言語チェック→文単位の矛盾/捏造除去）。"""
        text = self._fix_language(text)

        if not self.numerical_data or not self.numerical_data.前年比:
            return text

        has_negative = self._has_any_negative_value()
        known_amounts = self._known_amounts()

        sentences = re.split(r"(?<=。)", text)
        kept = []
        for sentence in sentences:
            if any(term in sentence for term in self._FORBIDDEN_TERMS):
                continue
            if not has_negative and any(w in sentence for w in self._LOSS_NARRATIVE_WORDS):
                continue
            if any(w in sentence for w in self._FABRICATED_COMPARISON_WORDS):
                continue
            found_amounts = self._AMOUNT_PATTERN.findall(sentence)
            if any(amt not in known_amounts for amt in found_amounts):
                continue  # 数値データに実在しない金額＝捏造の疑いが強い

            contradiction = False
            for label, trend in self.numerical_data.前年比.items():
                if label not in sentence:
                    continue
                is_down = "減少" in trend or "低下" in trend
                is_up = "増加" in trend or "上昇" in trend
                if is_down and any(w in sentence for w in self._UP_WORDS):
                    contradiction = True
                    break
                if is_up and any(w in sentence for w in self._DOWN_WORDS):
                    contradiction = True
                    break
            if not contradiction:
                kept.append(sentence)
        return "".join(kept).strip()

    def _llm_chat(self, system_prompt, user_prompt, num_predict):
        """Ollamaへの1リクエストをまとめたヘルパー。失敗時は例外を投げる。"""
        import httpx

        resp = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": 0.2,
                    "num_predict": num_predict,
                    "num_ctx": 8192,
                    "repeat_penalty": 1.3,
                    "repeat_last_n": 256,
                },
            },
            timeout=240,
        )
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
        return self._truncate_repetition(content)

    def _metric_bullet(self, label):
        value = getattr(self.numerical_data, label)
        trend = self.numerical_data.前年比.get(label, "")
        suffix = f"（{trend}）" if trend else ""
        return f"- **{label}**: {value}{suffix}"

    def _render_metrics_markdown(self):
        """数値セクションはAIに文章化させず、Pythonで直接組み立てる（数値取り違え対策）。"""
        sections = [
            ("収益性（売上・各種利益とその前年比）", ["営業収益", "営業利益", "税引前利益", "当期純利益"]),
            ("財務健全性（総資産・純資産・自己資本比率）", ["総資産", "純資産", "自己資本比率"]),
            ("資本効率・株価指標（ROE・PER）", ["ROE", "PER"]),
            ("キャッシュ・フローの状況（営業CF・投資CF・財務CFそれぞれの前年比）", ["営業CF", "投資CF", "財務CF"]),
        ]
        parts = []
        for title, labels in sections:
            bullets = "\n".join(self._metric_bullet(label) for label in labels)
            parts.append(f"## {title}\n\n{bullets}")
        return "\n\n".join(parts)

    def _truncate_repetition(self, text):
        """小型モデルが同じ文を繰り返すループに陥った場合、初回の重複位置で打ち切る。

        見出しの言い回しだけ微妙に変えながら本文の文は一字一句同じ、という反復も
        起きるため、段落単位ではなく文単位（「。」区切り）で重複を検知する。
        repeat_penalty等のデコード設定だけでは反復ループを完全には防げないため、
        コード側でも検知して安全に切り捨てる（LLMの出力を無条件に信用しない設計方針）。
        """
        paragraphs = re.split(r"(\n\s*\n)", text)  # 区切りも保持して復元できるようにする
        seen_sentences = set()
        kept = []
        for part in paragraphs:
            if part.strip() == "":
                kept.append(part)
                continue

            stop = False
            for sentence in re.split(r"(?<=。)", part):
                normalized = re.sub(r"\s+", "", sentence)
                if len(normalized) < 15:
                    continue  # 短い見出し等は誤検知しやすいので対象外
                if normalized in seen_sentences:
                    stop = True
                    break
                seen_sentences.add(normalized)

            if stop:
                break
            kept.append(part)

        # 直前の見出しだけが残って本文が無いまま終わる見た目を避ける
        while kept and (kept[-1].strip() == "" or kept[-1].strip().startswith("#")):
            kept.pop()

        return "".join(kept).rstrip()

    def _fallback_report(self, narrative_summary=""):
        """LLM未利用時、抽出済みの数値だけで簡易レポートを組み立てる。"""
        title = f"# {self.numerical_data.年度} 財務指標サマリー（簡易版・LLM未使用）"
        parts = [title, "", self._render_metrics_markdown()]
        if narrative_summary:
            parts += ["", "## 事業リスク・経営方針", "", narrative_summary]
        return "\n".join(parts)

    def _fallback_answer(self, query, context=""):
        q = query.lower()
        if self.numerical_data is not None:
            data = self.numerical_data
            # より限定的なキーワードを先にチェックする（例:「自己資本比率」は
            # 「自己資本」を含むためROEのチェックより先に判定する必要がある）
            if any(k in q for k in ["営業利益", "営業益"]):
                return self._with_trend("営業利益", data.営業利益)
            if any(k in q for k in ["営業収益", "売上高", "売上"]):
                return self._with_trend("営業収益", data.営業収益)
            if any(k in q for k in ["税引前利益", "税引前"]):
                return self._with_trend("税引前利益", data.税引前利益)
            if any(k in q for k in ["当期純利益", "純利益"]):
                return self._with_trend("当期純利益", data.当期純利益)
            if any(k in q for k in ["自己資本比率", "持分比率"]):
                return self._with_trend("自己資本比率", data.自己資本比率)
            if any(k in q for k in ["roe", "自己資本利益率"]):
                return self._with_trend("ROE", data.ROE)
            if any(k in q for k in ["純資産"]):
                return self._with_trend("純資産", data.純資産)
            if any(k in q for k in ["総資産"]):
                return self._with_trend("総資産", data.総資産)
            if any(k in q for k in ["営業cf", "営業キャッシュ", "キャッシュ・フロー", "キャッシュフロー"]):
                return self._with_trend("営業CF", data.営業CF)
            if any(k in q for k in ["per", "株価収益率"]):
                return self._with_trend("PER", data.PER)

        preview_source = context or self.full_text[:1200]
        if preview_source:
            preview = preview_source[:1200].replace("\n", " ")
            return f"PDFの内容を簡易抽出しました。質問: {query}\n\n{preview}"

        return f"PDFの解析に失敗しました。質問: {query}"

    def _with_trend(self, label, value):
        trend = self.numerical_data.前年比.get(label)
        if trend:
            return f"{label}は {value} です。({trend})"
        return f"{label}は {value} です。"