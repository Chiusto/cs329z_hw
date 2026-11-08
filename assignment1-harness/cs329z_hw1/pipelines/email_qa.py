from cs329z_hw1.types import Email, LMCallable
from typing import Callable
from pydantic import BaseModel, Field, ValidationError
from typing import Optional
import json
import re


class Reply(BaseModel):
    stop: bool
    answer: Optional[str] = None
    # 这个字段如果没传值，就调用 list() 现场生成一个空列表作为默认值。
    support: list[str] = Field(default_factory=list)


def strip_code_fence(text: str) -> str:
    # 剥掉 ```json ... ``` 这种围栏
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), flags=re.S | re.I)
    return m.group(1).strip() if m else text.strip()


def email_qa(
    question: str,
    search: Callable[[str, int], list[Email]],
    lm: LMCallable,
) -> dict:
    """
    思路：
    把问题喂给search函数,得到相关的邮件,再给lm进行总结

    1.这里的查询是直接使用给出的问题吗？
    检索器和LLM组成循环,而且md中说明另一封邮件使用问题本身的词搜索不到,因此是需要lm给出关键词的。
    不过可以第一次直接使用问题本身去查询,如果得不到答案,再让lm生成关键词进行检索。

    2.怎么实现lm对循环的控制？跳数是限制的,但是不是固定的。
    返回json,然后parse,取值分析判断,做好异常处理，还有json格式不对的时候再进行重试。
    并且提示词应该是不断累加的，上下文要增长；另外做好上下文隔离，比如生成检索提示词的会话是单独的。
    字段设计:
        停止    01控制是否继续
        回复    生成回复或者无回复
    提示词设计:
        注入当前状态    最大循环和当前循环，便于使lm直到自己还有多少预算

    3.如何对json格式的回复进行格式检查？
    使用pydantic库
    """
    jump = 3
    k = 5
    prompt = """你是一个多跳问答助手，根据已有信息只按json格式生成回复
                `stop`: bool —— False 表示继续，True 表示停止；
                `answer: str | None` 一个简短答案，找不到时为 None。
                `support: list[str]` 答案所依据的邮件 id。每封必须是本次调用期间 `search` 返回过的邮件。
            JSON格式示例: 
            {
            "stop": false,
            "answer": "对方要求本周五前回复报价",
            "support": ["mail_1024", "mail_1031"]
            }
            """
    seen: list[str] = []
    keyword_prompt = "根据上下文,生成关键词以便于能够检索到相关的邮件"
    for i in range(jump):
        if i == 0:
            found = search(question, k)
            seen.extend(e["id"] for e in found)
            prompt += str(found)
        else:
            keyword = lm([{"role": "user", "content": keyword_prompt}])
            found = search(keyword, k)
            seen.extend(e["id"] for e in found)
            prompt += str(found)
        think_prompt = f"跳数最大为{jump}，当前跳数为{i}，请控制好剩余的跳数预算"
        prompt += think_prompt
        for attempt in range(5):
            raw = lm([{"role": "user", "content": prompt}])
            response = strip_code_fence(raw)
            try:
                data = Reply.model_validate(json.loads(response))
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = f"不是合法 JSON: {e}"
                print(f"第 {attempt} 次失败：{last_error}")
                prompt += f"\n\n上一次输出不是合法 JSON（{e}），请只输出一个 JSON 对象，不要代码块。"
                continue
            break
        else:
            return {"answer": None, "support": []}
        if data.stop:
            break
    support = [i for i in data.support if i in seen]
    return {"answer": data.answer, "support": support}


"""
简单回顾：
    双层循环，外层控制跳数，内层控制LM生成内容的合法性
    外层中，做一次if判断，如果第一次，直接按照问题进行检索；否则lm单独做一次请求，生成关键词，然后检索。
    最终返回合法的字典值。
"""
