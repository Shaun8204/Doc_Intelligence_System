from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db import DB
from app.schemas import AskRequest, AskResponse, ChunkOut, IngestResponse
from app.services.pipeline import DocumentIntelligencePipeline

settings = get_settings()
setup_logging(settings.log_level)
LOGGER = logging.getLogger(__name__)

app = FastAPI(title='Document Intelligence System', version='1.0.0')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

pipeline = DocumentIntelligencePipeline()
db = DB()


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    LOGGER.exception('Unhandled error: %s', exc)
    return JSONResponse(status_code=500, content={'detail': 'Internal server error'})


@app.get('/')
def serve_ui() -> FileResponse:
    return FileResponse(Path('ui/index.html'))


@app.post('/ingest', response_model=IngestResponse)
async def ingest(files: list[UploadFile] = File(...)) -> IngestResponse:
    if not files:
        raise HTTPException(status_code=400, detail='No files provided.')

    tmp_dir = Path('data/uploads')
    tmp_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    for f in files:
        suffix = Path(f.filename).suffix.lower()
        if suffix not in {'.pdf', '.txt', '.docx'}:
            raise HTTPException(status_code=400, detail=f'Unsupported extension for {f.filename}')
        target = tmp_dir / f.filename
        content = await f.read()
        target.write_bytes(content)
        saved_paths.append(target)

    doc_ids, count = pipeline.ingest_documents(saved_paths)
    return IngestResponse(ingested_docs=doc_ids, chunks_created=count)


@app.post('/ask', response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    if not payload.query.strip():
        raise HTTPException(status_code=400, detail='Query must not be empty')
    return pipeline.ask(
        query=payload.query,
        doc_ids=payload.doc_ids,
        top_k=payload.top_k,
        top_n=payload.top_n,
    )


@app.get('/doc/{doc_id}/chunks', response_model=list[ChunkOut])
def get_doc_chunks(doc_id: str) -> list[ChunkOut]:
    rows = db.get_chunks(doc_id)
    if not rows:
        raise HTTPException(status_code=404, detail='Document not found or has no chunks')
    return [
        ChunkOut(
            doc_id=row['doc_id'],
            section_title=row['section_title'],
            clause_id=row['clause_id'],
            chunk_text=row['chunk_text'],
            start_char=row['start_char'],
            end_char=row['end_char'],
        )
        for row in rows
    ]


app.mount('/ui', StaticFiles(directory='ui'), name='ui')


if __name__ == '__main__':
    import uvicorn

    uvicorn.run('app.main:app', host='0.0.0.0', port=8000)
