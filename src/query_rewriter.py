# ==================================================
# QUERY REWRITING
# ==================================================

def rewrite_query(
    llm,
    query
):

    query = query.strip()

    # ==================================================
    # SKIP REWRITING FOR SHORT QUERIES
    # ==================================================

    if len(query.split()) <= 3:

        return query

    rewrite_prompt = f"""
You are a healthcare query rewriter.

Rewrite ONLY healthcare-related queries
for better semantic retrieval.

If the query is:
- unrelated to healthcare
- unclear
- technical AI terminology
- abbreviations/acronyms

then return the original query unchanged.

Rules:
- Return ONLY the rewritten query
- Do NOT explain
- Do NOT expand abbreviations
- Keep it concise

User Query:
{query}
"""

    rewritten_response = llm.invoke(
        rewrite_prompt
    )

    return rewritten_response.content.strip()