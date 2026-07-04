# vs_upsert.py

from dotenv import load_dotenv
load_dotenv()

import logging
import os
from typing import List, Dict, Any

from google.cloud import aiplatform_v1

logger = logging.getLogger(__name__)

# --- Config ---
# SECURITY NOTE: no hardcoded fallback project here. Falling back silently to
# somebody's real project number meant a misconfigured deployment would write
# to the wrong (real) GCP project. Fail loudly instead.
PROJECT_ID = os.getenv("GOOGLE_CLOUD_PROJECT")
if not PROJECT_ID:
    raise RuntimeError("GOOGLE_CLOUD_PROJECT must be set")

LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
INDEX_ID_PAPERS = os.getenv("VS_PAPERS_INDEX_ID")
INDEX_ID_KB = os.getenv("VS_KB_INDEX_ID")

if not all([INDEX_ID_PAPERS, INDEX_ID_KB]):
    raise RuntimeError("VS_PAPERS_INDEX_ID and VS_KB_INDEX_ID must be set")

# Full index resource names
PARENT_PAPERS = f"projects/{PROJECT_ID}/locations/{LOCATION}/indexes/{INDEX_ID_PAPERS}"
PARENT_KB = f"projects/{PROJECT_ID}/locations/{LOCATION}/indexes/{INDEX_ID_KB}"

# Use *regional* endpoint for Vertex Vector Search
client_options = {
    "api_endpoint": f"{LOCATION}-aiplatform.googleapis.com",
}

client = aiplatform_v1.IndexServiceClient(client_options=client_options)

# How many datapoints to send per remove request.
_REMOVE_BATCH = 100


def _to_float_list(vec) -> list[float]:
    if hasattr(vec, "tolist"):
        return [float(x) for x in vec.tolist()]
    return [float(x) for x in vec]


def upsert_datapoints(index_parent: str, items: List[Dict[str, Any]]) -> None:
    """
    items: [{"id": str, "vector": list-like embedding}, ...]
    """
    datapoints = []
    for item in items:
        vid = str(item["id"])
        emb = _to_float_list(item["vector"])
        dp = aiplatform_v1.IndexDatapoint(
            datapoint_id=vid,
            feature_vector=emb,
        )
        datapoints.append(dp)

    if not datapoints:
        return

    req = aiplatform_v1.UpsertDatapointsRequest(
        index=index_parent,
        datapoints=datapoints,
    )
    logger.info("Upserting %d datapoints", len(datapoints))
    client.upsert_datapoints(request=req)


def remove_datapoints(index_parent: str, datapoint_ids: List[str]) -> None:
    """
    Remove datapoints from a Vector Search index.

    SECURITY/PRIVACY NOTE: previously, deleting a Library document only removed
    its Firestore metadata — the embedding vectors stayed in the index forever.
    'Deleted' content therefore still existed and still influenced retrieval.
    This actually removes the vectors.
    """
    ids = [str(i) for i in datapoint_ids if i]
    for start in range(0, len(ids), _REMOVE_BATCH):
        batch = ids[start : start + _REMOVE_BATCH]
        req = aiplatform_v1.RemoveDatapointsRequest(
            index=index_parent,
            datapoint_ids=batch,
        )
        logger.info("Removing %d datapoints", len(batch))
        client.remove_datapoints(request=req)


def upsert_papers(items: List[Dict[str, Any]]) -> None:
    upsert_datapoints(PARENT_PAPERS, items)


def upsert_kb(items: List[Dict[str, Any]]) -> None:
    upsert_datapoints(PARENT_KB, items)


def remove_kb_datapoints(datapoint_ids: List[str]) -> None:
    remove_datapoints(PARENT_KB, datapoint_ids)
