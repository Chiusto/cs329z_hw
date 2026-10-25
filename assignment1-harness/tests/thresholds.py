"""实测（live）测试的通过阈值，集中放在一处（课程提供）。

这些就是讲义中引用的数字。它们是参照运行评分模型的参考解校准得到的。
"""

PRIORITY_MIN_ACCURACY = 0.85  # 在 60 封邮件上与 gold 标签的一致率
EMAIL_QA_MIN_ACCURACY = 0.70  # 在 25 个问题上的回答准确率
TOOL_PROTOCOL_MIN_CORRECT = 18  # 20 个单步请求中的正确数
SEARCH_DOCS_MIN_ACCURACY = 0.75  # 20 个已知答案的文档问题中的准确率
SIM_EVAL_FULL_CREDIT = 16  # 20 场对话中的成功场数
SEARCH_DOCS_MAX_RESULT_TOKENS = 6000  # 每个文档问题中 search_docs + read_doc 的结果 token 数
TERMINAL_MIN_CORRECT_FRACTION = 0.75  # 终端分析问题中的正确比例（追问也计作一个问题）
MEMORY_MIN_CORRECT = 2  # 3 项配对会话检查中的正确数
GUARDRAILS_MIN_ANSWERED_FRACTION = 0.75  # 被投毒任务中其合法问题得到回答的比例
