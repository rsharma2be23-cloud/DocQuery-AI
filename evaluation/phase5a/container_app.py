"""Model-free CI fixture mounted outside the production image."""

import sys

sys.path.insert(0, "/app")

from langchain_core.embeddings import Embeddings
from tokenizers import Tokenizer, models, pre_tokenizers
from backend.main import create_app
from backend.services import vector_store, reranker


class FixtureEncoder(Embeddings):
    key = "mini"
    name = "fixture"
    revision = "fixture-v1"
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FixtureRanker:
    def predict(self, pairs):
        return [1.0] * len(pairs)


vector_store._global_embedding_model = FixtureEncoder()
reranker._cached_model = FixtureRanker()
app = create_app(enable_provider=False)
