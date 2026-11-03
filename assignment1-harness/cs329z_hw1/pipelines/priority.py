import re
from dataclasses import dataclass
from pathlib import Path
from cs329z_hw1.data import REPO_ROOT
from cs329z_hw1.data import load_emails,emails_on
from cs329z_hw1.llm import LM

# cd .\assignment1-harness\cs329z_hw1\
# uv run python -m cs329z_hw1.pipelines.priority
# 测试： uv run pytest tests/test_priority.py -m live -s

RUBRIC_PATH = REPO_ROOT/"data"/"priority_rubric.md"
_LABEL_RE = re.compile(r"LABEL\s*[:：]\s*(urgent|normal|ignore|unknown)", re.IGNORECASE)
lm = LM()

@dataclass
class PriorityResult:
    label: str
    reason: str

class PriorityClassifier:
    VALID_LABELS = frozenset({"urgent","normal","ignore"})
    def __init__(self,llm_client:lm,rubric_path: str | Path = RUBRIC_PATH):
        self.llm = llm_client
        self.rubric = self._load_rubric(rubric_path)

    def run_priority(self,email)->PriorityResult:
        """分类单封邮件。返回标签与理由（理由非空）。"""
        prompt = self._build_prompt(email)
        raw = self._call_llm(prompt)
        return self._parse(raw)

    def _load_rubric(self,path:str|Path)->str:
        """读取评分标准文件内容。"""
        with open(path,encoding="utf-8") as f:
            return f.read()

    def _build_prompt(self,email)->str:
        """组装提示：评分标准 + 标签定义/陷阱 + 邮件内容 + 输出格式。"""

        # ---------- 第一段：角色与判断视角 ----------
        # 交代模型身份、站在收件人角度、以邮件日期为基准
        role = """你是一个邮件管理助手，需要将邮件按照规则标记优先级。"""

        # ---------- 第二段：评分标准原文 ----------
        rubric_section = f"""{self.rubric}"""   # 原样嵌入，前后加引导语

        # ---------- 第三段：标签定义与陷阱提醒 ----------
        # 三个标签各一句定义 + 单独列反直觉陷阱
        labels_section = """
        urgent（紧急）：收件人必须尽快行动或作出决定；\n
        normal（普通）：写给该收件人或某小型工作小组的正当工作或私人邮件，未来两个工作日内没有截止期限；\n
        ignore（忽略）：收件人可以不读且毫无损失的邮件：来自供应商的广告和垃圾邮件、新闻通讯和新闻摘要、发给大量员工名单的公告（活动、培训、设施通知），以及不要求收件人做任何事的自动通知。\n
        """

        # ---------- 第四段：邮件内容 ----------
        # From / To / Date / Subject / Body 逐项列出，缺失给占位
        email_section = f"""\
        From: {email.get('from','(unknown sender)')}
        To: {','.join(email.get('to',[])) or '(no recipients)'}
        Date: {email.get('date','(no date)')}
        Subject: {email.get('subject','(no subject)')}
        Body: {email.get('body','(no body)')}
        """

        # ---------- 第五段：输出格式约束 ----------
        # 两行 LABEL: / REASON:，只能用三个标签，无法判断不要臆造
        output_section = """\
        请严格按以下两行格式回复，不要有多余内容：
        LABEL: <仅限三个值之一：urgent / normal / ignore>
        REASON: <用一句话说明理由>

        规则：
        - LABEL 只能写 urgent、normal 或 ignore 之一，全部小写。
        - REASON 必须非空，且须结合这封邮件的具体情况（发件人、截止时间、
            要求了什么行动）说明判断依据。
        - 如果邮件信息实在不足以判断，LABEL 写 unknown，但不要因为
            措辞夸张（如主题里有 "URGENT"）就轻易使用 unknown——先用
            评分标准推断最接近的标签。
        - 除此之外不要输出任何解释、列表或多余文字。    
        """   

        # ---------- 拼接 ----------
        return "\n\n".join([
            role,
            rubric_section,
            labels_section,
            email_section,
            output_section,
        ])
    
    def _call_llm(self,prompt:str)->str:
        """发起一次 LLM 调用，返回纯字符串。"""
        messages = [
            {"role":"system","content":"你是邮件优先级分类助手。"},
            {"role":"user","content":prompt},
        ]
        return self.llm(messages)
    
    def _parse(self,raw:str)->PriorityResult:
        """从回复中解析标签与理由；未声明标签记为 unknown。"""
        text = raw.strip()
        if not text:
            return PriorityResult(label="unknown",reason="(no reply)")
        m = _LABEL_RE.search(text)
        if m:
            return PriorityResult(label=m.group(1).lower(),reason=text)
        low = text.lower()
        for label in ("urgent", "normal", "ignore"):
            if label in low:
                return PriorityResult(label=label,reason=text)
        return PriorityResult(label="unknown",reason=text[:200])


# def main():
#     clf = PriorityClassifier(lm)
#     # 拿10封做测试
#     for email in load_emails()[:10]:
#         print(email["id"],email["subject"])
#         r = clf.run_priority(email)
#         print(r)
#         print("=================================")
# if __name__ == "__main__":
#     main()



