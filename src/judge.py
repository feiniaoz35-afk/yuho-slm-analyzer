def llm_judge(pipeline, query, context, answer):

    prompt = f"""
質問
{query}

参考文書
{context}

AI回答
{answer}

10点満点で評価してください
"""

    output = pipeline(prompt, max_new_tokens=200)

    return output[0]["generated_text"]