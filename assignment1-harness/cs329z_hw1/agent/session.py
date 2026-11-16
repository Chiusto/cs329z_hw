import copy
from typing import Optional

from cs329z_hw1.agent.tool_protocol import tool_protocol
from cs329z_hw1.agent.tool_registry import ToolRegistry
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens
from cs329z_hw1.types import AgentConfig, AgentResult
from cs329z_hw1.agent.cardinal_tools import build_tools, with_extras

"""
后面几个问题都在run_agent_session()中展开，应该创建一个session对象进行操作就完事了。
session的内部属性对各类消息进行保存，然后内部方法在保存的消息上进行操作。
"""


class Session:
    def __init__(self, lm, tools, config):
        self.lm = lm
        if tools is None:
            self.tools = build_tools(config)
        else:
            self.tools = with_extras(tools, config)
        self.config: Optional[AgentConfig] = config
        self.transcript: list[dict] = []
        self.mode = config.mode
        self.registry = ToolRegistry(self.tools)
        self.system_prompt = tool_protocol.render_tools(self.registry.schemas())

    def set_mode(self, mode: str) -> None:
        if mode not in ("auto", "confirm"):
            raise ValueError("mode must be 'auto' or 'confirm'")
        self.mode = mode

    def _build_messages(self) -> list[dict]:
        """把回复构造成消息"""
        messages = [{"role": "system", "content": self.system_prompt}]
        for event in self.transcript:
            if event["type"] in ("user", "assistant"):
                messages.append({"role": event["type"], "content": event["content"]})
            elif event["type"] in ("tool_result", "error"):
                messages.append({"role": "user", "content": event["content"]})
        return messages

    def _finish(self, status: str, text: str) -> AgentResult:
        """信息封装成对象"""
        return AgentResult(
            text=text,
            status=status,
            transcript=copy.deepcopy(self.transcript),
        )

    def send(self, user_message: str) -> AgentResult:
        """
        这里实现agent loop的基本逻辑
        每次lm调用返回两个东西：文本、状态。

        1. 请求过程中，提示词如何整理
            lm请求时，应该是拿transcript去请求的，上下文要注入进去。
        但是这里这里有个 JSON格式约束 的提示词，每次都放进去太过于重复了，
        那就每次只注入 用户信息，循环内临时使用JSON约束提示词，然后把结果注入回transcript就好了。
            另外list[str]建议都取出然后构建提示词，这样也可以在f""中自己添加额外的信息。

        2. 报错信息注入问题
        我觉得还是注入上下文吧

        3.最后直接用ai生成的了，我自己实现的缺失了token计算的逻辑，还有对消息格式的考虑，
        以及这里每次回复应该都是按照工具调用的格式来的，我没有利用好前面已有的代码。

        思路总结：
            - 循环开始前：拿到session配置中的最大轮次，分配变量对错误次数和token的使用进行计算。
            - 开始请求前，先计算已有花费是否超出。
            - 请求失败这里也要做异常处理，并且添加信息到消息中去。
              请求不管是否成功都要进行token花费的计算，并且添加到上下文中去。
            - 拿到请求后是按照工具调用协议进行解析的，文本和工具调用都走工具调用协议解析。
              如果解析为工具，则按照工具调用协议进行验证和执行，将调用结果加入上下文；
              非工具则上下文直接添加文本，错误则上下文添加错误信息。
        """
        self.transcript.append({"type": "user", "content": user_message})
        malformed = 0
        spent = 0

        for _ in range(self.config.max_turns):
            if spent >= self.config.token_budget:
                return self._finish(
                    "token_budget", "已达到 token 预算上限，任务尚未完成。"
                )

            messages = self._build_messages()
            try:
                reply = self.lm(messages)
            except OutputTruncated as exc:
                reply = exc.text
                spent += count_message_tokens(messages) + count_tokens(reply)
                self.transcript.append({"type": "assistant", "content": reply})
                self.transcript.append(
                    {
                        "type": "error",
                        "content": f"模型输出在 max_tokens 处被截断：{exc}",
                    }
                )
                malformed += 1
                if malformed >= 3:
                    return self._finish("malformed", "连续多次回复格式错误，任务中止。")
                continue

            spent += count_message_tokens(messages) + count_tokens(reply)
            self.transcript.append({"type": "assistant", "content": reply})

            parsed = tool_protocol.parse_response(reply)
            if parsed.error:
                self.transcript.append({"type": "error", "content": parsed.error})
                malformed += 1
                if malformed >= 3:
                    return self._finish("malformed", "连续多次回复格式错误，任务中止。")
                continue

            if parsed.tool_call is None:
                return self._finish(
                    "done", parsed.text or reply.strip() or "（模型没有返回文本）"
                )

            call = parsed.tool_call
            self.transcript.append(
                {"type": "tool_call", "name": call.name, "args": call.args}
            )

            bad = self.registry.validate(call.name, call.args)
            if bad is not None:
                self.transcript.append(
                    {
                        "type": "tool_result",
                        "name": call.name,
                        "status": bad.status,
                        "content": bad.content,
                    }
                )
                malformed += 1
                if malformed >= 3:
                    return self._finish("malformed", "连续多次回复格式错误，任务中止。")
                continue

            result = self.registry.execute(call.name, call.args)
            self.transcript.append(
                {
                    "type": "tool_result",
                    "name": call.name,
                    "status": result.status,
                    "content": result.content,
                }
            )
            malformed = 0

        return self._finish("max_turns", "达到本轮最大模型调用次数，任务尚未完成。")
