# qdrant_api_key = eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6NzM0YmQ1YTQtN2M1NC00YTBiLTlhODctOTE4ZDA3ODgyYmZkIn0.s4gOnnZyQeityin6OUl26066-NT0nS8GLDjffAJanFY
# qdrant_cluster_endpoint=https://29b23fe9-0a14-494b-a59b-8f509af0b5c6.eu-central-1-0.aws.cloud.qdrant.io
from dotenv import load_dotenv
from langchain_openai.chat_models import ChatOpenAI
from langchain_openai.embeddings import OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics.collections import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from app.config import settings

load_dotenv()

judge_llm = LangchainLLMWrapper(
    ChatOpenAI(api_key=settings.openai_api_key, model=settings.better_model)
)
metrics = [
    Faithfulness(),
    ContextPrecision(),
    ContextRecall(),
    AnswerRelevancy(),
    AnswerCorrectness(),
]
embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings())
