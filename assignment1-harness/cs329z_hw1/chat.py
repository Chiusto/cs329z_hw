"""在终端里与你的 agent 对话（课程提供）。

    uv run python -m cs329z_hw1.chat [--mode confirm|auto] [--memory-dir DIR] [--out DIR]

这会用 ``cs329z_hw1.adapters.run_agent_session(LM(), None,
config)`` 构建一个会话，因此它会在评分模型上运行你完整的 Cardinal 工具集。
你就是用户：在 confirm 模式下，你会被要求批准工具调用，并且 ``ask_user``
的问题会交给你。输入 ``exit`` 或按 Ctrl-D 退出。

每段对话在结束时都会被保存为 ``runs/chat-<timestamp>.json``
（或保存在 --out 下）：完整的事件对话记录，加上你输入的内容和
agent 回复的内容，以及模型用量。题目（field_notes）要求你
提交这些文件。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 使得从任何目录都能导入 `cs329z_hw1.adapters`

from cs329z_hw1.llm import LM
from cs329z_hw1.types import AgentConfig
from cs329z_hw1.user import ConsoleUser


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your Cardinal Agent.")
    parser.add_argument("--mode", choices=["confirm", "auto"], default="confirm")
    parser.add_argument("--memory-dir", type=Path, default=Path(".lm_cache/chat_memory"))
    parser.add_argument("--out", type=Path, default=Path("runs"), help="where to save the conversation")
    args = parser.parse_args()

    from cs329z_hw1 import adapters  # 你的接线（wiring）

    config = AgentConfig(
        mode=args.mode,
        user=ConsoleUser(),
        memory_dir=args.memory_dir,
        aux_lm=LM(tag="chat/aux"),
    )
    lm = LM(tag="chat")
    session = adapters.run_agent_session(lm, None, config)
    print(f"Cardinal Agent ({args.mode} mode, memory in {args.memory_dir}). Type exit to leave.")
    started = time.strftime("%Y%m%d-%H%M%S")
    turns: list[dict] = []
    while True:
        try:
            message = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.lower() in ("exit", "quit"):
            break
        if not message:
            continue
        result = session.send(message)
        note = "" if result.status == "done" else f" [stopped: {result.status}]"
        print(f"\nagent{note}> {result.text}")
        turns.append({"user": message, "agent": result.text, "status": result.status})

    if turns:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / f"chat-{started}.json"
        record = {
            "started": started,
            "mode": args.mode,
            "model": lm.model,
            "turns": turns,
            "transcript": session.transcript,
            "usage": {"agent": lm.usage(), "aux": config.aux_lm.usage()},
        }
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"Saved this conversation to {path}")


if __name__ == "__main__":
    main()
