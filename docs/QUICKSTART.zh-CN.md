# X-Harness 中文快速上手指南

**X-Harness** 是论文 *Toward Agentic Robotics: A Large-Scale Study of Harness Design for Robot-Use Agents*
([arXiv:2611.34778](https://arxiv.org/abs/2611.34778)) 的官方代码库。核心思想是让视觉语言模型（VLM）编写可审计的
**策略代码（Policy Code）**，在闭环中统一调度机器人基础策略（VLA / WAM）、3D 感知工具与运动原语，在无需微调基础模型权重的前提下显著提升任务成功率。

## 1. 60 秒 CPU 快速体验（无需 GPU，无需 API Key）

本仓库内置轻量级纯 CPU 桌面仿真环境（`mock`），可直接验证离线策略代码、HTML 回放与半在线看门狗救援：

```bash
# 方式 A：直接从 GitHub 安装（适合快速试用与生成模板）
pip install "git+https://github.com/google-research/x-as-policies.git"
xharness wizard --non-interactive --write-starter starter.py
xharness run --benchmark mock --task pick_cube --program starter.py --seeds 1000 --replay replay.html

# 方式 B：克隆仓库并可编辑安装（包含全部示例、脚本与测试）
git clone https://github.com/google-research/x-as-policies.git
cd x-as-policies
pip install -e ".[dev]"

# 运行交互式向导与内置记忆任务对比（基础策略 0/10 vs 冻结策略代码 10/10）
xharness wizard
xharness run --program programs/mock/button_unmask_swap/policy_alone.py
xharness run --program programs/mock/button_unmask_swap/reference.py \
  --out run_report.json --replay replay.html
python examples/01_quickstart.py
```

在浏览器中直接打开 `replay.html` 即可逐帧检查相机画面、机械臂末端位姿、动作与看门狗触发记录。

## 2. 三种运行时层级与策略代码契约

所有策略程序（自由 Python 或 `coro` / `rules` / `bt` / `pddl` / `rekep` 五种结构化形式）统一实现三个方法，由 `ProgramHost` 进行静态 AST 审计与超时保护：

```python
class Program:
    def set_task(self, instruction, obs, vision): ...   # 回合初始化
    def get_action(self): ...                           # 返回 {"control": ...} 动作字典
    def update_step(self, outcome, obs, vision): ...    # 闭环状态更新
```

- **Offline（离线冻结，`--tier offline`）**：在测试时零 VLM 调用，以 **16.7–25 Hz** 在 CPU 上闭环执行冻结代码。
- **Semi-online（半在线救援，`--tier semi_online`）**：默认运行冻结代码，仅当任务无关看门狗检测到停滞、空抓、掉落或过早 `done` 时触发有界多轮 VLM 救援。
- **Full-online（全在线，`--tier full_online`）**：每步由 VLM 直接输出动作 JSON（零训练回合冷启动）。

## 3. 本地监控面板、MCP 服务与开源模型

```bash
# 1. 启动本地 Web 监控面板（实时查看进化曲线、运行报告与 HTML 回放）
xharness monitor . --port 8770

# 2. 启动无状态 MCP 服务（供 Claude Code / Codex / Gemini CLI 等编程智能体直接调用）
xharness serve-mcp                                 # 默认 stdio 传输
xharness serve-mcp --transport http --port 8780    # 本地 HTTP (POST /mcp)

# 3. 使用本地开源模型（vLLM / SGLang / Ollama，默认端口 8080）或 OpenRouter 进化策略代码
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
xharness evolve --benchmark mock --task button_unmask_swap \
  --vlm-provider local --vlm-model <model-id> --form rules --rounds 4 \
  --cache replies.jsonl --export-sft evo_sft.jsonl \
  --out programs/mock/button_unmask_swap/local_rules.py
```

更多本地开源模型配置详见 [docs/open_models.md](open_models.md)。

## 4. 校验并回放 Hugging Face 开源策略与日志

所有 **1,454,642 条去重轨迹、4,025 条汇总单元与 15,489 份带 SHA-256 校验的策略程序** 均已托管在 Hugging Face 数据集
[`yuxianglai117/x-as-policies`](https://huggingface.co/datasets/yuxianglai117/x-as-policies)：

```bash
pip install -e ".[artifacts]"
hf download yuxianglai117/x-as-policies --repo-type dataset --local-dir ./x-as-policies

# 校验完整性、统计总数并重新计算 Table 2 关键单元
python scripts/verify_released_logs.py --local-dir ./x-as-policies \
  --check-integrity --summary --verify-tables

# 筛选并通过 ProgramHost 审计可运行策略，在 CPU 上执行干跑校验
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --list --benchmark libero --role evolved_final --runnable-only --audit --limit 10
python scripts/replay_released_policy.py --local-dir ./x-as-policies \
  --program-id <program_id> --dry-run
```

## 5. 延伸阅读（英文完整文档）

- 15 分钟完整教程：[docs/HUMAN_GUIDE.md](HUMAN_GUIDE.md)
- 8 大仿真基准与隔离环境配置：[docs/benchmarks.md](benchmarks.md)
- 7 条实证结论与完整 Table 1 / Table 2 结果：[docs/results.md](results.md)
- 评估完整性与执行速度说明：[docs/integrity_and_speed.md](integrity_and_speed.md)
- 开源数据集校验、回放与 SFT 导出：[docs/released_artifacts.md](released_artifacts.md)
- 策略服务、VLM 后端与感知工具：[docs/policies_and_tools.md](policies_and_tools.md)
- 扩展新策略、工具、基准与实体机械臂桥接：[docs/extending.md](extending.md)
