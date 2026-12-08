> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 保龄球馆球道精排与油型打散及落油维护窗重排引擎

面向保龄球馆排道员与联赛调度系统的纯 Python 3.11 标准库后端服务，负责球手偏好解析、油膜特征稳健归一化、数值稳定精排打分、油型比例守恒打散、落油维护半开窗过滤、策略版本传播与离线 NDCG/多样性评测。

## 目录结构

- `src/bowling_lane_rank/alley_store.py`：SQLite WAL 持久化台账、乐观锁版本控制与原子快照导出
- `src/bowling_lane_rank/pipeline.py`：精排重排与策略换版编排入口
- `src/bowling_lane_rank/cli.py`：命令行工具（`demo`、`degraded`、`rank`、`policy-publish`、`eval`）
- `src/bowling_lane_rank/server.py`：标准库 `ThreadingHTTPServer` 与 `dispatch()` 路由入口
- `src/bowling_lane_rank/bowler_ctx_prep/`：球手预约上下文解析与边界校验
- `src/bowling_lane_rank/probe_guard_telemetry/`：中位数/MAD 探头尖峰稳健隔离与 Mann-Kendall/Theil-Sen 中段油膜磨损趋势筛查
- `src/bowling_lane_rank/oilfilm_welford_norm/`：Welford 在线油膜特征归一化
- `src/bowling_lane_rank/lane_match_ranker/`：批不变性精排打分与平移 Softmax 概率校准
- `src/bowling_lane_rank/pattern_div_mix/`：滑动窗口去连屏与最大余额油型配额打散
- `src/bowling_lane_rank/oiler_maint_rerank/`：半开落油维护窗剔除与重排
- `src/bowling_lane_rank/alley_policy_vault/`：策略版本发布、乐观锁与配置指纹传播
- `src/bowling_lane_rank/lane_rank_log/`：排序凭据留痕与配置失效拦截
- `src/bowling_lane_rank/bowling_ndcg_eval/`：含空相关集防护的 NDCG/MRR/多样性评估

## 尖峰隔离与磨损降级

- 新铺球道读数一致时，单次探头尖峰由中位数/MAD 稳健隔离，仅替换尖峰球道读数，其他球道的标准化向量与匹配概率逐位不变；零方差列由 $\varepsilon$ 护栏输出有限分数。
- 中段油膜持续变薄走时序筛查（Mann-Kendall $\tau$ + Theil-Sen 斜率），一次性下探不构成磨损；命中磨损的球道对有效 logit 扣罚降权，原始分保留，清单 `wear_verdicts`/`probe_spike_verdicts` 写明依据。
- 晚间联赛可用 `POST /api/lanes/rank-batch` 批量评分（共享策略快照与连接池、流式不缓冲），`bench` 子命令校验吞吐、p95 尾时延与峰值内存 SLO。

## 快速运行

```bash
PYTHONPATH=src python3 -m bowling_lane_rank.cli demo
PYTHONPATH=src python3 -m bowling_lane_rank.cli degraded
PYTHONPATH=src python3 -m bowling_lane_rank.cli bench --batch-size 64
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

启动 HTTP 服务（容器内默认映射宿主机 `20214 -> 8000`）：

```bash
PYTHONPATH=src python3 -m bowling_lane_rank.server --host 0.0.0.0 --port 8000
```
