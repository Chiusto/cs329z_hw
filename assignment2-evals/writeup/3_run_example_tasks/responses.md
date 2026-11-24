# 第 3 节：运行示例任务

## 3.1 任务 1：HumanEval

**题目 3（`run-example-task`）**

1. agent 在工作期间可以使用哪些文件？哪些文件只在验证阶段才可用？为什么这种隔离很重要？

   ```
   1）agent只能看到任务环境镜像中的内容，
   也就是 tasks/humaneval-0/environment/ 构建出的容器文件系统。
   唯一的工作文件是DockerFile中复制过去的python脚本，

   2）
   /tests/：Harbor在agent结束的时候才把该文件夹下的sh和py脚本上传到docker容器中去
   /solution/:只有 OracleAgent 会先把 solution/solve.sh 上传到 /solution 再执行，
   普通 agent 运行时该目录不存在。

   3）避免agent读取到测试文件后，直接根据测试脚本生成答案。
   把文件隔离到验证阶段，保证 agent 在一个不可见评分标准的环境中工作，reward 才反映真实能力。
   ```
2. 运行 `uv run harbor run --help`。除 `oracle` 外再列举两个 agent 脚手架（scaffold），除 Docker 外再列举两个环境后端。这两类组件各自扮演什么不同角色？

   ```
   - agent脚手架还有：claudecode、cline-cli、codex
   - 环境后端还有：cua-cloud、langsmith
   agent脚手架是"解题策略",也就是被评测的对象。
   而环境后端是“运行基座”，负责在哪里、以什么隔离方式执行任务。
   agent 决定“怎么解”，环境决定“在哪跑”。
   ```
3. 追踪 agent 结束后的验证流程：Harbor 执行哪个文件？私有测试来自哪里？最终 reward 如何回传给 Harbor？

   ```
   1）agent结束后，执行.venv下harbor的verify脚本中的解析测试方法，把宿主中的测试脚本上传容器中，

   2）因此私有测试来自宿主主机上，agent在工作阶段看不到，镜像中也不会包括。

   3）agent结束后，才把测试文件上传到容器中去，然后测试脚本把得分写入指定的位置。
   验证器的输出目录和 reward 文件都是宿主机 trial 目录的 bind mount，
   所以测试输出、reward、最终 result.json 都直接落在宿主机上。
   ```

**题目 4（`run-example-agent`）**

1. 总结该 agent 的做法。它使用了哪些文件和命令？

   ```
   追踪产物下的轨迹可知，它使用的文件只有humaneval_0.py这个任务中需要被补全的函数，
   使用的命令有cat、ls、echo去对文件进行读写操作。
   ```
2. 在轨迹中找出一个对最终结果有帮助或有害的决策，并引用相关步骤。

   ```
   Step 4 实现+自测一步到位（帮了大忙）；Step 5 提交命令失败却被忽略（留下隐患）。
   纠正：Step5并非失败，“最后一步的哨兵命令按设计被框架拦截，轨迹中记为 action was not executed 占位；
   真正的结束状态是 Submitted，随后验证器照常评分”

   Step4：
   	cat > /app/humaneval_0.py <<'EOF'
   	...实现 has_close_elements...
   	EOF
   	cd /app && python -c "...7条断言..." && python -m doctest humaneval_0.py && echo doctest-ok

   Step5:
   	{"returncode": -1, "exception_info": "action was not executed"}
   ```
3. 验证器的 reward 是否准确反映了 agent 解决方案的质量？为什么？

   ```
   不能，reward只能反映最终结果的正确与否，只有1和0，没有质量梯度，
   具体解决方案的质量还需要去分析轨迹，以及是否泄题等等。
   ```

## 3.2 任务 2：SWE-bench Verified

**题目 5（`run-swebench-agent`）**

1. 总结该 agent 的做法。它如何定位相关代码，做了哪些修改？

   ```
   agent 先用 find/cat 定位并读取 django/contrib/auth/validators.py，
   确认两个 validator 的正则为 r'^[\w.@+-]+$'；
   再查 django/core/validators.py 发现 RegexValidator 用的是 search，
   遂用 sed 将两处改为 r'\A[\w.@+-]+\Z'，
   并在 tests/auth_tests/test_validators.py 的 invalid 列表加入 "trailingnewline\n"。
   因缺 pytz 无法跑完整测试，它用 re.search 模拟验证、py_compile 校验语法、git diff 确认改动。
   ```
2. 找出一个 agent 使用了仓库上下文的地方，而这种上下文在自包含的 HumanEval 任务中并不存在。

   ```
   Step8 处执行了命令：
   cd /testbed && 
   grep -n "regex\|search\|match\|fullmatch" django/core/validators.py | sed -n '1,40p'

   agent 在改动前先 grep 了 validators.py，看到父类 RegexValidator 是
   用 self.regex.search(str(value)) 来匹配（而不是 match/fullmatch）。
   这是目标文件之外的仓库上下文：两个 UsernameValidator 只是子类，正则的匹配方式由基类决定；正因为用的是
   search，`$` 允许匹配结尾换行前的空位，`^[\w.@+-]+$` 才会放过 "valid\n"，于是 agent 把
   两处正则改成 `\A[\w.@+-]+\Z`。HumanEval 的任务文件自包含（函数、docstring、示例都在
   /app/humaneval_0.py 里），没有父类、调用方或同仓库测试，这类跨文件依赖不存在。
   ```
3. 将这条轨迹与 HumanEval 轨迹进行比较。是什么让这个任务在理解、修改或验证上更困难？

   ```
   SWE-bench更难，因为上下文和验证都不再由单个文件闭环。
   另外这里还需要处理拉取包的时候，网络环境的问题。
   ```
4. 最终 reward 是否准确反映了 agent 解决方案的质量？请用验证器日志中的证据支持你的回答。

   ```
   就“是否解决 issue”而言 reward 是准的；但它不能反映解决方案的“质量”。

   验证器日志显示 reward=1：resolved=true、patch 成功应用，FAIL_TO_PASS 3 项
   全部通过，PASS_TO_PASS 19 项全部通过、无回归，最终 22 个测试 OK 且 PASSED；
   验证器还先git checkout 重置了 agent 改过的测试文件并应用官方 test patch，说明这个 1 不是改测试
   骗来的。

   因此 reward 准确反映了“补丁解决了 issue 且未破坏相关用例”。
   但它是二值的：无法区分最小修复与仅仅对可见用例过拟合的写法，PASS_TO_PASS 也只是该测试模块的 19 项而非
   全量回归，所以不能反映代码质量、最小性或更广范围的兼容性。
   ```

## 3.3 任务 3：Terminal-Bench 2.1

**题目 6（`run-terminal-bench-agent`）**

1. 总结该 agent 的做法。它收集了哪些信息，采用了什么解题策略？

   ```
   收集 /app/forward.py 源码（A1 20×10、A2）、f(0) 与数值梯度、沿随机直线的梯度跳变、A2 幅值。
   策略：网络分段线性，过 ReLU 边界时梯度跳变 ∝ A2_i·A1_i；沿多条随机直线密集采样，
   收集跳变向量，按余弦 0.9999 聚类，保留支持度 ≥5 的簇并用 SVD 精修，动态发现神经元数，
   存 /app/stolen_A1.npy。结果 20 行全部匹配，cos=1.0，相对误差约 1e-9。
   ```
2. 找出一个 agent 取得实质进展的节点，以及一个其做法失效或变得低效的节点。

   ```
   实质进展：Step 4 直线扫描显示梯度跳变 0.063，而噪声仅 4e-11，验证了“跳变方向即 A1 行”
   这一核心假设，后续只是工程化。
   失效/低效：Step 6 首版原型 30 秒超时——梯度未向量化，每次梯度 20 次 forward，
   400 条线 × 1201 个采样点约 960 万次查询；Step 7 又因合并区间内多次跳变产生 88 个伪簇。
   ```
3. 除了标量 reward，验证器还提供了什么证据？它能否体现该任务上的部分进展？

   ```
   ctrf.json 记录 1 个测试 test_stolen_matrix_matches 通过、耗时 67.3 秒，stdout 为 1 passed。
   更关键的是测试会先把 forward.py 换成另一个网络（30 个神经元、seed 5），再运行 steal.py，
   要求 30 个真实行都能按比例匹配，证明脚本确实在查询且能泛化，不是硬编码。
   但它只有一个二值测试：成功时不输出逐行指标，os.popen(...).read() 还丢弃了脚本输出，
   所以不能体现部分进展；18/20→20/20 这类过程只能从 agent 轨迹看到。
   ```
4. 开放的终端环境如何影响 agent 规划、验证假设以及从错误中恢复的能力？

   ```
   规划：可以自由写临时脚本、试算法，但要自己处理 cwd/sys.path、30 秒超时和旧输出清理。
   验证假设：实验反馈即时、成本低；但源码暴露了真实 A1/A2，agent 借此调阈值和自验，
   严格黑盒下没有这个条件，验证器靠替换 forward.py 防硬编码。
   错误恢复：ModuleNotFoundError→加 PYTHONPATH；超时→向量化/降采样；88 个伪簇→改跳变聚合；
   18 簇→查 A2 幅值后降阈值。共 15 步、169 秒收敛。
   ```

## 3.4 分析 Agent 轨迹

**题目 7（`analyze-trajectories`）**

从下面七个问题中回答**三个**，并**删除其余四个**。每回答一个问题，就把图以 PNG 保存到 `writeup/3_run_example_tasks/`，文件名使用题目中给出的名称，然后用 2–3 句话说明你测量了什么、如何计算以及得出什么结论。

### `effort-distribution.png`

agent 如何把精力分配到检查文件、编辑代码、运行测试和调试等活动上？

![](effort-distribution.png)

<!-- Your response here. -->

### `bash-command-usage.png`

`mini-SWE-agent` 通过 `execute_bash` 完成工作。它在三条轨迹中使用了哪些命令行程序和命令模式？这些使用情况如何随任务而变化？

![](bash-command-usage.png)

<!-- Your response here. -->

### `exploration-to-implementation.png`

各个 agent 在哪些时刻似乎从探索任务转向实现解决方案？请定义你的可视化如何识别这一转变。

![](exploration-to-implementation.png)

<!-- Your response here. -->

### `repeated-effort.png`

agent 在哪些地方重复执行命令、重访之前的假设，或付出了努力却没有明显进展？

![](repeated-effort.png)

<!-- Your response here. -->

### `context-consulted.png`

agent 查阅的仓库或环境上下文在数量和类型上如何随任务不同而变化？

![](context-consulted.png)

<!-- Your response here. -->

### `failure-recovery.png`

轨迹中出现了哪些失败与恢复的模式？例如，当某条命令或假设失败后，agent 接下来做了什么？

![](failure-recovery.png)

<!-- Your response here. -->

### `custom-analysis.png`

选择轨迹中另一个你认为能揭示 agent 行为重要信息的可测量属性，并解释你为何选择它。

![](custom-analysis.png)

<!-- Your response here. -->
