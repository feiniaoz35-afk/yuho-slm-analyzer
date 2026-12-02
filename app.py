import os
import streamlit as st

st.set_page_config(page_title="Financial RAG Analyzer", page_icon="📄")
st.title("Financial RAG Analyzer")

uploaded_file = st.file_uploader("PDFをアップロード", type=["pdf"])
query = st.text_input("質問を入力", "この会社の営業収益は?")

col1, col2 = st.columns(2)
ask_clicked = col1.button("質問する")
report_clicked = col2.button("レポート生成")

if (ask_clicked or report_clicked) and uploaded_file is not None:
    temp_path = "./tmp_uploaded.pdf"
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getvalue())

    try:
        with st.spinner("解析中..."):
            from src.rag_analyzer import HybridAnalyzer

            analyzer = HybridAnalyzer(temp_path)
            analyzer.prepare()

            if report_clicked:
                result_text = analyzer.generate_report()
            else:
                result_text = analyzer.analyze(query)

        st.success("完了")
        st.markdown(result_text)

        if report_clicked:
            st.download_button(
                "レポートをMarkdownでダウンロード",
                data=result_text,
                file_name=f"{analyzer.numerical_data.年度}_財務分析レポート.md",
                mime="text/markdown",
            )

        if analyzer.last_sources:
            with st.expander("根拠となった箇所"):
                for src in analyzer.last_sources:
                    st.markdown(f"**p.{src['page']}**")
                    st.write(src["text"])
    except Exception as exc:
        st.error(f"解析中にエラーが発生しました: {exc}")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
