"""09 · ingestion — the one place documents get loaded into Qdrant.
Orchestrates steps 04–08.

    local data/ files
        -> GCS  raw/maintenance-policies/   +  raw/other-data/    (upload)
        -> GCS  processed/...      (pdf/docx/pptx parsed to JSON, once — 05)
        -> chunk (06) -> embed (07) -> Qdrant collections (08)

Idempotent by default: a Qdrant collection that already has points in it is
left alone. Pass force=True to rebuild it from scratch. `ingest.py` (21) is
the runnable entry point; the app never ingests — it connects to what this
built.
"""

import glob
import logging
import os
from pathlib import Path
from langchain_core.documents import Document

from google.cloud import storage

from plant_assistant import config
from plant_assistant.document_loader import (
    extract_policy_category,
    load_documents_from_gcs,
    load_processed_documents_from_gcs,
)
from plant_assistant.processor import process_raw_to_json, parse_bytes
from plant_assistant.splitter import split_into_chunks
from plant_assistant.vector_store import build_vector_store, collection_exists

logger = logging.getLogger(__name__)

_LOCAL_MAINTENANCE_GLOB = os.path.join("data", "*")
_LOCAL_NOISE_GLOB = os.path.join("data", "noise", "*")


def upload_corpus_to_gcs() -> None:
    """Push the local data/ files to the GCS raw zone. Overwrites — cheap
    and keeps GCS in sync with the repo."""
    client = storage.Client(project=config.PROJECT_ID)
    bucket = client.bucket(config.GCS_BUCKET_NAME)

    pairs = [(_LOCAL_MAINTENANCE_GLOB, config.GCS_PREFIX), (_LOCAL_NOISE_GLOB, config.NOISE_GCS_PREFIX)]
    for local_glob, prefix in pairs:
        files = [f for f in glob.glob(local_glob) if os.path.isfile(f) and f.lower().endswith((".txt", ".pdf", ".docx", ".pptx"))]
        for path in files:
            blob = bucket.blob(f"{prefix}{os.path.basename(path)}")
            blob.upload_from_filename(path)
        logger.info("Uploaded %d file(s) -> gs://%s/%s", len(files), config.GCS_BUCKET_NAME, prefix)


def load_local_documents(include_noise: bool = False, data_dir=None) -> list[Document]:
    """Read the version-controlled corpus without GCS or its credentials."""
    root = Path(data_dir) if data_dir else Path(__file__).resolve().parent.parent / "data"
    paths = list(root.glob("*"))
    if include_noise:
        paths.extend((root / "noise").glob("*"))
    documents = []
    for path in sorted(paths):
        if not path.is_file() or path.suffix.lower() not in {".txt", ".pdf", ".docx", ".pptx"}:
            continue
        text = parse_bytes(path.name, path.read_bytes()).strip()
        if not text:
            continue
        category = extract_policy_category(text)
        if not include_noise and category not in config.MAINTENANCE_POLICY_CATEGORIES:
            continue
        documents.append(Document(page_content=text, metadata={
            "source": path.name, "policy_category": category,
            "source_path": path.relative_to(root).as_posix(),
        }))
    if not documents:
        raise RuntimeError("No indexable local documents found.")
    return documents


def ingest_maintenance_policies(force: bool = False) -> None:
    """The clean Maintenance-only collection the app connects to."""
    name = config.QDRANT_COLLECTION_NAME
    if collection_exists(name) and not force:
        logger.info("Collection '%s' already populated — skipping (use --force to rebuild).", name)
        return

    if config.STORAGE_BACKEND == "local":
        documents = load_local_documents()
    else:
        process_raw_to_json()
        documents = load_processed_documents_from_gcs(prefixes=(config.PROCESSED_MAINTENANCE_PREFIX,))
    chunks = split_into_chunks(documents)
    build_vector_store(chunks, hybrid=True, collection_name=name, force_recreate=force)
    logger.info("Ingested %d Maintenance document(s) -> %d chunk(s) into '%s'.", len(documents), len(chunks), name)


def ingest_noisy_corpus(force: bool = False) -> None:
    """The mixed Maintenance + noise collection used by demo_reliability.py and
    redteam_test.py to test retrieval against real cross-domain noise.

    Raw pdf/docx/pptx are parsed into the processed JSON zone first —
    always on force=True, otherwise only when that zone is still empty."""
    name = config.QDRANT_NOISY_COLLECTION_NAME
    if collection_exists(name) and not force:
        logger.info("Collection '%s' already populated — skipping (use --force to rebuild).", name)
        return

    if config.STORAGE_BACKEND == "local":
        documents = load_local_documents(include_noise=True)
    else:
        logger.info("Parsing raw files into the processed/ zone...")
        process_raw_to_json()
        documents = load_processed_documents_from_gcs()
        if not documents:
            raise RuntimeError("Still no processed documents after parsing — check the GCS raw zone.")

    chunks = split_into_chunks(documents)
    build_vector_store(chunks, hybrid=True, collection_name=name, force_recreate=force)
    logger.info(
        "Ingested %d document(s) (Maintenance + noise) -> %d chunk(s) into '%s'.",
        len(documents), len(chunks), name,
    )


def run_ingestion(force: bool = False, maintenance: bool = True, noisy: bool = True, upload: bool = True) -> None:
    config.check_api_keys(ingestion_only=True)
    if upload and config.STORAGE_BACKEND == "gcs":
        upload_corpus_to_gcs()
    if maintenance:
        ingest_maintenance_policies(force=force)
    if noisy:
        ingest_noisy_corpus(force=force)
