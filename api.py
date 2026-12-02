import os

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

app = FastAPI(title="Financial RAG Analyzer")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze(pdf: UploadFile = File(...), query: str = Form(...)):
    try:
        contents = await pdf.read()
        temp_path = "./tmp_uploaded.pdf"
        with open(temp_path, "wb") as f:
            f.write(contents)

        from src.rag_analyzer import HybridAnalyzer

        analyzer = HybridAnalyzer(temp_path)
        analyzer.prepare()
        answer = analyzer.analyze(query)
        return {"answer": answer, "sources": analyzer.last_sources}
    except Exception as exc:  # pragma: no cover - simple API error handling
        return JSONResponse(status_code=500, content={"error": str(exc)})


@app.post("/report")
async def report(pdf: UploadFile = File(...)):
    try:
        contents = await pdf.read()
        temp_path = "./tmp_uploaded_report.pdf"
        with open(temp_path, "wb") as f:
            f.write(contents)

        from src.rag_analyzer import HybridAnalyzer

        analyzer = HybridAnalyzer(temp_path)
        analyzer.prepare()
        report_text = analyzer.generate_report()
        return {
            "report": report_text,
            "sources": analyzer.last_sources,
            "numerical_data": analyzer.numerical_data.to_dict(),
        }
    except Exception as exc:  # pragma: no cover - simple API error handling
        return JSONResponse(status_code=500, content={"error": str(exc)})
