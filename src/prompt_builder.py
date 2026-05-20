def build_prompt(
    context,
    question
):

    prompt = f"""
You are a healthcare AI assistant.

Answer ONLY from the given context.

If information is unavailable,
say exactly:

The information is not available in the uploaded healthcare documents.

Context:
{context}

Question:
{question}
"""

    return prompt