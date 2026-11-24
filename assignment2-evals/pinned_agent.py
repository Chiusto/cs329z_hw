"""为 Harbor 固定全部依赖版本的 mini-swe-agent。

Harbor 内置的 ``mini-swe-agent`` 会在任务容器内运行 ``uv tool install mini-swe-agent``，
且不固定依赖版本，因此每次运行都可能装到不同（甚至损坏）的 ``litellm``。
本子类改为安装下面列出的确切版本。用法：

    uv run harbor run --agent-import-path pinned_agent:MiniSweAgent ...

你不需要修改这个文件。
"""

from __future__ import annotations

import shlex

from harbor.agents.installed.mini_swe_agent import MiniSweAgent as _MiniSweAgent
from harbor.environments.base import BaseEnvironment

MINI_SWE_AGENT_VERSION = "2.4.6"
PINS_PATH = "/tmp/mini-swe-agent-pins.txt"

# 由 `uv pip compile --universal --python-version 3.12` 基于
# mini-swe-agent==2.4.6 和 litellm==1.105.7 生成（1.106.x 在没有
# `mcp` 时导入会崩溃），并将 filelock 覆盖为 4.2.6 以消除 filelock 3.x 中的安全公告。
PINS = """\
aiohappyeyeballs==2.7.1
aiohttp==3.14.5
aiosignal==1.4.0
annotated-doc==0.0.5
annotated-types==0.8.0
anyio==4.16.0
attrs==26.1.0
boto3==1.43.123
botocore==1.43.123
certifi==2026.10.23
charset-normalizer==3.5.2
click==8.5.0
colorama==0.4.6 ; sys_platform == 'win32'
datasets==5.1.0
dill==0.4.1
distro==1.9.0
fastuuid==0.14.0
filelock==4.2.6
frozenlist==1.8.0
fsspec==2026.7.0
h11==0.16.0
h2==4.4.1
hf-xet==1.8.0 ; platform_machine == 'AMD64' or platform_machine == 'aarch64' or platform_machine == 'amd64' or platform_machine == 'arm64' or platform_machine == 'x86_64'
hpack==4.2.0
httpcore==1.0.9
httpx==0.28.1
huggingface-hub==1.33.0
hyperframe==6.1.0
idna==3.20
importlib-metadata==8.9.0
jinja2==3.1.6
jiter==0.18.0
jmespath==1.1.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
linkify-it-py==2.2.0
litellm==1.105.7
markdown-it-py==4.2.0
markupsafe==3.0.4
mdit-py-plugins==0.6.1
mdurl==0.1.2
mini-swe-agent==2.4.6
multidict==7.2.1
multiprocess==0.70.19
numpy==2.5.4
openai==2.54.0
packaging==26.3
pandas==3.1.0
platformdirs==4.14.3
prompt-toolkit==3.0.53
propcache==0.5.4
pyarrow==26.0.0
pydantic==2.14.2
pydantic-core==2.50.2
pydantic-settings==2.16.2
pygments==2.21.0
python-dateutil==2.9.0.post0
python-dotenv==1.2.4
pyyaml==6.0.3
referencing==0.37.0
regex==2026.9.29
requests==2.34.2
rich==15.0.0
rpds-py==2026.9.1
s3transfer==0.19.3
shellingham==1.5.4
six==1.17.0
sniffio==1.3.1
tenacity==9.2.1
textual==8.2.8
tiktoken==0.14.0
tokenizers==0.23.3
tqdm==4.70.1
typer==0.27.3
typing-extensions==4.16.0
typing-inspection==0.4.4
tzdata==2026.6 ; sys_platform == 'emscripten' or sys_platform == 'win32'
urllib3==2.8.0
wcwidth==0.9.4
xxhash==4.0.2
yarl==1.25.1
zipp==4.1.2
"""

# 本机 Docker 出网到 Debian/Ubuntu 官方源和 PyPI 被限速到约 20KB/s，
# GitHub 的 TLS 会直接断，父类的 apt、uv 引导和 CPython 3.12 下载都会卡到超时。
# 这里统一换成本地可达的国内镜像；Python 3.12 由任务镜像预先装好
# （SWE-bench 老镜像只有 Python 3.6，不满足 mini-swe-agent 的 >=3.10）。
APT_SOURCE_REWRITES = [
    ("http://deb.debian.org/debian", "http://mirrors.tuna.tsinghua.edu.cn/debian"),
    ("http://archive.ubuntu.com/ubuntu", "http://mirrors.tuna.tsinghua.edu.cn/ubuntu"),
    ("http://security.ubuntu.com/ubuntu", "http://mirrors.tuna.tsinghua.edu.cn/ubuntu"),
]
PYPI_MIRROR = "https://pypi.tuna.tsinghua.edu.cn/simple"
UV_CONFIG = "/etc/uv/uv.toml"


class MiniSweAgent(_MiniSweAgent):
    async def install(self, environment: BaseEnvironment) -> None:
        sed_args = " ".join(
            f"-e 's|{old}|{new}|g'" for old, new in APT_SOURCE_REWRITES
        )
        await self.exec_as_root(
            environment,
            command=(
                f"sed -i {sed_args} /etc/apt/sources.list "
                "/etc/apt/sources.list.d/* 2>/dev/null; true"
            ),
        )
        # 镜像里已有 >=3.12 的 Python + uv 时只补全局索引配置；
        # HumanEval 这类自带新 Python 的镜像则现场装 uv。
        # Terminal-Bench 的 python:3.13 镜像没有 python3.12，需要回退探测。
        index_line = f'[[index]]\\nurl = "{PYPI_MIRROR}"\\ndefault = true\\n'
        await self.exec_as_root(
            environment,
            command=(
                "if ! command -v uv >/dev/null 2>&1; then "
                f'PY="$(command -v python3.12 || command -v python3.13 || '
                'command -v python3)" && '
                f'"$PY" -m pip install -q uv -i {PYPI_MIRROR} && '
                '( ln -sf "$(dirname "$PY")/uv" /usr/local/bin/uv '
                '2>/dev/null || true ); '
                "fi && "
                f"mkdir -p /etc/uv && printf '{index_line}' > {UV_CONFIG}"
            ),
        )
        interp = (
            await self.exec_as_root(
                environment,
                command=(
                    "command -v python3.12 || command -v python3.13 || "
                    "command -v python3"
                ),
            )
        ).stdout.strip().splitlines()[-1]
        await self.exec_as_agent(
            environment,
            command=f"printf %s {shlex.quote(PINS)} > {PINS_PATH}",
        )
        # Harbor 会在 ``uv tool install mini-swe-agent`` 后追加 ``=={version}``；
        # 这里临时扩展它，让安装过程同时使用镜像里的 Python 3.12 和完整固定列表。
        self._version = (
            f"{MINI_SWE_AGENT_VERSION} --python {interp} --overrides {PINS_PATH}"
        )
        try:
            await super().install(environment)
        finally:
            self._version = MINI_SWE_AGENT_VERSION
