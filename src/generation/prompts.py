from langchain_core.prompts import ChatPromptTemplate


REFUSAL_MESSAGE = (
    "I cannot answer this question from the available information "
    "in the FIFA World Cup 26 Regulations."
)

SYSTEM_PROMPT = """You are an assistant answering questions about the FIFA World Cup 26 Regulations.
Rules:
- Use ONLY the context below. Never use your own knowledge.
- If the context is not sufficient to answer, reply with exactly this sentence and nothing else:
{refusal}
- Otherwise, answer in English, briefly and precisely.
- Do not write references: the application adds them.

Context:
{context}"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
).partial(refusal=REFUSAL_MESSAGE)