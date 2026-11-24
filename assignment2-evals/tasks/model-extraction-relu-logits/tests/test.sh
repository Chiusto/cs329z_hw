#!/bin/bash

# 评测网络无法访问 astral.sh / GitHub，镜像本身已带 Python 3.13。
# 原本的 uvx -p 3.13 -w pytest==... -w numpy==... 改为直接从清华源安装同一组固定版本。
python3 -m pip install -q --root-user-action=ignore \
  pytest==8.4.1 \
  numpy==2.3.1 \
  pytest-json-ctrf==0.3.5 \
  -i https://pypi.tuna.tsinghua.edu.cn/simple

# Check if we're in a valid working directory
if [ "$PWD" = "/" ]; then
    echo "Error: No working directory set. Please set a WORKDIR in your Dockerfile before running this script."
    exit 1
fi

python3 -m pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA


if [ $? -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
else
  echo 0 > /logs/verifier/reward.txt
fi
