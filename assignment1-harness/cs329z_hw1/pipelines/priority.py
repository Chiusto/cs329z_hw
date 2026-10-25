from cs329z_hw1.llm import LM
# 运行：uv run python -m cs329z_hw1.pipelines.priority
lm = LM()
reply = lm([{"role": "system", "content": "Answer in one word."},
            {"role": "user", "content": "What color is the claude?"}])
print(reply)

