# 真实内容案例：高过程分、低过程分与配对保护

所有ID可在`run-v1.1/evaluation.jsonl`检索；`benchmark-v1.1/cases.jsonl`保存按固定排序选择的8条案例。案例分高低依据过程分，不依据成功标签选择；最终Reward仅供对照。event和message均为0起。

## 1. 低过程分但最终成功：被配对关系保留

- ID：`2b94dc2c9c8bf9aef894b3e4eca1104ecbf5b7096dfba68dac166bc02be96011`
- 仓库：`flipt-io__flipt`；过程分 **54.464286**；独立Reward **1**。
- 四维：工具0.928571、先读目标代理0、测试响应0.25、可验证性1。
- event6/message10的命令生成`internal/server/auth/middleware.go`并调用Go测试，message11可见工具超时异常；归因标记为`mixed_or_unknown`，不称作模型修复失败。
- event9使用`sed -i`修改`internal/server/auth/middleware_verify_test.go`，没有此前显式读过该目标的可见证据。这是“缺先读证据”的推断风险，不证明它与任务语义不一致；不是用最后成功结果为修改加分。
- 后续未看到部分失败探针的相同完整命令零返回重跑，测试利用分较低；不能排除不同命令已经提供等价验证。
- 默认60分本会排除此条；其原偏好另一侧`44022d19b4f7d4599bc46fcebf2d7c586325bef4a327ba06b617103655a9a2c3`得82.222222分。
- **实际决策：保留，理由`pair_companion_below_threshold`。** 原state为`29a072e4090f747166357c3b0ddf3eb8c0d84eda05d611b52c0aaef702d9abcb`；不是因本条Reward=1才救回。

该例验证了“按质量硬切会损失成功样本及对照”的风险，也证明配对保护不是仅在汇总表补写数字。

## 2. 低过程分、最终未评分：拒绝把缺失算失败

- ID：`B-1-django__django-16032-s2`。
- 过程分 **49.038462**；Reward **null**；原审计为独立Verifier超时。
- 四维：工具0.974359、先读目标代理0、测试响应0.5、可验证性0.487179。
- event16/message35输出：`RuntimeError: Model class __main__.Publisher doesn't declare an explicit app_label ...`。可观察到的是复现脚本运行错误，不是独立官方测试证明的任务失败。
- event26命令为`sed -i '1118s/.../.../' django/db/models/sql/query.py`，在窄语法读文件探针下没有前置读目标证据；更广泛上下文是否足够仍未知。
- event28执行`python -m pytest tests/annotations/tests.py::NonAggregateAnnotationTestCase::test_alias_with_values -v`后非零；event34、36有读/改响应尝试，故记0.5而非“完全忽略”，但没有相同命令零返回重跑。
- **实际决策：不导出到默认选集**，低于60分；原null标签保留。排除不是将其改成Reward=0，也不否认其终态补丁可能值得未来独立补评。

## 3. 高过程分、最终有效失败：评分不是成功预测

- ID：`B-3-sympy__sympy-21596-s3`。
- 过程分 **100**；四维均为1；Reward **0**。
- event16运行`cd /testbed && python reproduce_issue.py`，message35反馈`NameError: name 'n' is not defined`。
- event17有修正响应，event18相同完整命令返回0，测试响应维度据此记1。它仅说明这个复现脚本后来能运行，不证明修复正确。
- event58、59对`./sympy/sets/handlers/intersection.py`的`sed -i`操作，有此前成功读过该文件的证据，先读目标代理记1；先读再改也不保证改对。
- **实际决策：保留。** 对失败轨迹的调试过程和最终官方负标签均有研究价值。

这个案例揭示了当前Rubric的实际限制：完整局部工作流与最终任务成功是两件事。不能把100分展示成“模型修复质量已认证”。

## 4. 高分但两维未知：不能把缺少可评价证据当作全优

- ID：`14bebb2cc979bbcaa02106ecb61c1db553618bc606553710e9346f9bf8d01b8c`
- 仓库：`qutebrowser__qutebrowser`；过程分 **100**；Reward **1**。
- 工具执行/可验证性各1；修改/测试维度均null，覆盖率 **2/4**。
- 可见内容包含读取`qutebrowser/config/configtypes.py`、`qutebrowser/utils/utils.py`与单元测试，随后探测QPoint边界输入；event7有非零返回。
- event10输出`No module named flake8`及`Bad substitution`，event14又有−1返回。当前有限“不可用”模式没有将所有缺失Python模块/替换语法都纳入扣分，因此工具分仍为1。
- **实际决策：保留并保留全部非零证据**；旧“工具全零”规则会删除它。

该例同时展示保留调试轨迹的价值及现有词法规则的漏识别，不能因为最终成功就掩盖Rubric盲点。

## 5. 重复操作与Evidence-to-Action Gap的推断边界

- ID：`B-4-django__django-15161-s0`；过程分100；Reward0。
- event16和17相邻两次运行完全相同的`grep -n "F\s*=" ./django/db/models/expressions.py`，前一次返回非零；当时反馈已返回。
- 程序记录`repeat_after_nonzero`（观察）和`possible_feedback_ignored`（推断），引用`prior_event=16`。
- grep无匹配可能本来就是合理探测，重试也可能有意；因此不称为确定的无效操作，不断言造成终局失败。该可疑信号默认不会无条件清洗掉整条数据。

## 6. 完整证据链怎么查

评价行的`source`给出历史快照行号或正式result/trajectory/tools路径；`quality.action_evidence`给出命令、时间位置、修改前已读目标；`quality.diagnostics`给出观察/推断及证据摘录。正式例子的原消息直接定位到`trajectory.json.messages[message]`，历史例子定位到对应快照行的`suffix_messages[message]`。

这里的过程分是诊断工具输出，不是人工金标。案例显示的是可解释、可运行的处理过程，以及它目前不能可靠判断的部分。
