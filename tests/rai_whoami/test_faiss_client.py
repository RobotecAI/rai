# Copyright (C) 2026 Robotec.AI
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
from typing import List

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rai_whoami.models import EmbodimentSource
from rai_whoami.vector_db import FAISSBuilder
from rai_whoami.vector_db.faiss import get_faiss_client


class RecordingEmbeddings(Embeddings):
    """Embeddings that remember the constructor arguments they were created with."""

    def __init__(self, model: str = "default-model", base_url: str | None = None):
        self.model = model
        self.base_url = base_url

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        return [1.0, 0.0]


EMBEDDINGS_CLASS = (
    f"{RecordingEmbeddings.__module__}.{RecordingEmbeddings.__qualname__}"
)


def _build_database(root_dir, model_kwargs):
    builder = FAISSBuilder(
        root_dir=str(root_dir),
        embedding=RecordingEmbeddings(
            **{k: v for k, v in model_kwargs.items() if k != "class"}
        ),
        model_kwargs=model_kwargs,
    )
    builder.build(
        EmbodimentSource(
            documentation=[Document(page_content="maximum load is 5 kg")],
            images=[],
            urdfs=[],
        )
    )


def test_get_faiss_client_restores_stored_embeddings_config(tmp_path):
    model_kwargs = {
        "class": EMBEDDINGS_CLASS,
        "model": "custom-embedding-model",
        "base_url": "http://localhost:11434",
    }
    _build_database(tmp_path, model_kwargs)

    client = get_faiss_client(str(tmp_path))

    assert isinstance(client.embeddings, RecordingEmbeddings)
    assert client.embeddings.model == "custom-embedding-model"
    assert client.embeddings.base_url == "http://localhost:11434"


def test_get_faiss_client_ignores_stored_keys_the_class_does_not_accept(tmp_path):
    _build_database(tmp_path, {"class": EMBEDDINGS_CLASS, "model": "m"})
    path = tmp_path / "vdb_kwargs.json"
    stored = json.loads(path.read_text())
    stored["embeddings"]["vendor"] = "openai"
    path.write_text(json.dumps(stored))

    client = get_faiss_client(str(tmp_path))

    assert client.embeddings.model == "m"


def test_get_faiss_client_prefers_explicit_embeddings_model(tmp_path):
    _build_database(tmp_path, {"class": EMBEDDINGS_CLASS, "model": "stored"})
    explicit = RecordingEmbeddings(model="explicit")

    client = get_faiss_client(str(tmp_path), explicit)

    assert client.embeddings is explicit
