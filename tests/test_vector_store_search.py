from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from qdrant_client.http import models as qmodels

from database.vector_store import search


def _make_point(text: str, source: str, page: int, score: float) -> SimpleNamespace:
    return SimpleNamespace(
        payload={"text": text, "source": source, "page": page},
        score=score,
    )


def _mock_query_response(points: list[SimpleNamespace]) -> SimpleNamespace:
    return SimpleNamespace(points=points)


@patch("database.vector_store.get_embedder")
@patch("database.vector_store.embed_query")
@patch("database.vector_store.settings")
def test_search_hybrid_enabled_with_sparse(mock_settings, mock_embed_query, mock_get_embedder):
    mock_settings.qdrant_collection = "test_collection"
    mock_settings.hybrid_enabled = False  # explicitly overridden by argument below
    mock_get_embedder.return_value = MagicMock()
    mock_embed_query.return_value = (
        [0.1, 0.2, 0.3],
        qmodels.SparseVector(indices=[10, 42], values=[0.8, 0.5]),
    )

    mock_client = MagicMock()
    mock_client.query_points.return_value = _mock_query_response(
        [_make_point("Chunk A", "doc.pdf", 3, 0.91)]
    )

    matches = search(
        client=mock_client,
        user_query_raw="query text",
        top_k=5,
        hybrid_enabled=True,
    )

    assert len(matches) == 1
    assert matches[0] == {
    "text": "Chunk A",
    "source": "doc.pdf",
    "page": 3,
    "score": 0.91,
    "chunk_id": None,
    }


    mock_client.query_points.assert_called_once()
    call_kwargs = mock_client.query_points.call_args.kwargs
    assert call_kwargs["collection_name"] == "test_collection"
    assert call_kwargs["limit"] == 5
    assert call_kwargs["with_payload"] is True
    assert len(call_kwargs["prefetch"]) == 2
    assert call_kwargs["prefetch"][0].using == "dense"
    assert call_kwargs["prefetch"][0].limit == 20  # max(top_k, 20)
    assert call_kwargs["prefetch"][1].using == "sparse"
    assert call_kwargs["prefetch"][1].limit == 20
    assert isinstance(call_kwargs["query"], qmodels.FusionQuery)
    assert call_kwargs["query"].fusion == qmodels.Fusion.RRF


@patch("database.vector_store.get_embedder")
@patch("database.vector_store.embed_query")
@patch("database.vector_store.settings")
def test_search_hybrid_disabled_uses_dense_only(mock_settings, mock_embed_query, mock_get_embedder):
    mock_settings.qdrant_collection = "test_collection"
    mock_settings.hybrid_enabled = True
    mock_get_embedder.return_value = MagicMock()
    mock_embed_query.return_value = (
        [0.4, 0.5, 0.6],
        qmodels.SparseVector(indices=[7], values=[0.9]),
    )

    mock_client = MagicMock()
    mock_client.query_points.return_value = _mock_query_response(
        [_make_point("Dense chunk", "doc.pdf", 1, 0.77)]
    )

    matches = search(
        client=mock_client,
        user_query_raw="semantic lookup",
        top_k=3,
        hybrid_enabled=False,
    )

    assert len(matches) == 1
    assert matches[0]["text"] == "Dense chunk"

    call_kwargs = mock_client.query_points.call_args.kwargs
    assert call_kwargs["query"] == [0.4, 0.5, 0.6]
    assert call_kwargs["using"] == "dense"
    assert call_kwargs["limit"] == 3
    assert "prefetch" not in call_kwargs


@patch("database.vector_store.get_embedder")
@patch("database.vector_store.embed_query")
@patch("database.vector_store.settings")
def test_search_hybrid_enabled_falls_back_when_sparse_empty(
    mock_settings, mock_embed_query, mock_get_embedder, caplog
):
    mock_settings.qdrant_collection = "test_collection"
    mock_settings.hybrid_enabled = True
    mock_get_embedder.return_value = MagicMock()
    mock_embed_query.return_value = (
        [0.7, 0.8, 0.9],
        qmodels.SparseVector(indices=[], values=[]),
    )

    mock_client = MagicMock()
    mock_client.query_points.return_value = _mock_query_response(
        [_make_point("Fallback chunk", "doc.pdf", 8, 0.65)]
    )

    matches = search(
        client=mock_client,
        user_query_raw="api embedding query",
        top_k=4,
    )

    assert len(matches) == 1
    assert matches[0]["text"] == "Fallback chunk"

    call_kwargs = mock_client.query_points.call_args.kwargs
    assert call_kwargs["query"] == [0.7, 0.8, 0.9]
    assert call_kwargs["using"] == "dense"
    assert call_kwargs["limit"] == 4
    assert "prefetch" not in call_kwargs
