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

   <!-- Your response here. -->
2. 在轨迹中找出一个对最终结果有帮助或有害的决策，并引用相关步骤。

   <!-- Your response here. -->
3. 验证器的 reward 是否准确反映了 agent 解决方案的质量？为什么？

   <!-- Your response here. -->

## 3.2 任务 2：SWE-bench Verified

**题目 5（`run-swebench-agent`）**

1. 总结该 agent 的做法。它如何定位相关代码，做了哪些修改？

   <!-- Your response here. -->
2. 找出一个 agent 使用了仓库上下文的地方，而这种上下文在自包含的 HumanEval 任务中并不存在。

   <!-- Your response here. -->
3. 将这条轨迹与 HumanEval 轨迹进行比较。是什么让这个任务在理解、修改或验证上更困难？

   <!-- Your response here. -->
4. 最终 reward 是否准确反映了 agent 解决方案的质量？请用验证器日志中的证据支持你的回答。

   <!-- Your response here. -->

## 3.3 任务 3：Terminal-Bench 2.1

**题目 6（`run-terminal-bench-agent`）**

1. 总结该 agent 的做法。它收集了哪些信息，采用了什么解题策略？

   <!-- Your response here. -->
2. 找出一个 agent 取得实质进展的节点，以及一个其做法失效或变得低效的节点。

   <!-- Your response here. -->
3. 除了标量 reward，验证器还提供了什么证据？它能否体现该任务上的部分进展？

   <!-- Your response here. -->
4. 开放的终端环境如何影响 agent 规划、验证假设以及从错误中恢复的能力？

   <!-- Your response here. -->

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
