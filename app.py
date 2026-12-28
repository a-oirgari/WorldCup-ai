"""Interface web (bonus) : uv run app.py"""
import gradio as gr

from src.pipelines.rag_chain import build_rag_chain

chain = build_rag_chain()


def respond(message, history):
    result = chain.invoke(message)
    if not result["sources"]:
        return result["answer"]
    sources = "\n".join(f"- {source}" for source in result["sources"])
    return f"{result['answer']}\n\n**Sources :**\n{sources}"


gr.ChatInterface(fn=respond, title="WorldCup AI").launch()
