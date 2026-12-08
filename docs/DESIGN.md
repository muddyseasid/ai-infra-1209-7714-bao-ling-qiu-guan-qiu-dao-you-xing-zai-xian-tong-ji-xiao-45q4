# 保龄球馆球道精排与油型打散及落油维护窗重排引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向保龄球馆多球道在线排位场景，串联油膜特征稳健标准化、批不变性精排、最大余额油型打散、半开落油维护窗重排与 SQLite WAL 策略版本传播的纯标准库后端引擎。
- 目标场景：球馆排道调度员与联赛编排系统在高峰时段为不同转速、球速及油型偏好的球手匹配球道，同时避开自动落油机与摆瓶机维护时段，并在维护计划或油型配额调整后即时失效下游缓存。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `bowler_ctx_prep` | 球手预约上下文解析与候选球道字段校验 | `pipeline.rank_bowling_lanes` | `src/bowling_lane_rank/bowler_ctx_prep/service.py` | `tests/test_bowler_ctx_prep.py` |
| `probe_guard_telemetry` | 中位数/MAD 探头尖峰稳健隔离与 Mann-Kendall/Theil-Sen 中段油膜磨损趋势筛查 | `pipeline.rank_bowling_lanes` | `src/bowling_lane_rank/probe_guard_telemetry/service.py` | `tests/test_probe_guard_telemetry.py`、`tests/test_probe_guard_integration.py` |
| `oilfilm_welford_norm` | Welford 单趟在线均值方差标准化与零方差保护 | `oilfilm_welford_norm.service.normalize_oil_profiles` | `src/bowling_lane_rank/oilfilm_welford_norm/service.py` | `tests/test_oilfilm_welford_norm.py` |
| `lane_match_ranker` | 批不变性球道匹配打分与平移 Softmax 校准 | `POST /api/lanes/rank` | `src/bowling_lane_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py` |
| `pattern_div_mix` | 滑动窗口去连屏与最大余额油型配额分配 | `pattern_div_mix.service.diversify_lanes` | `src/bowling_lane_rank/pattern_div_mix/service.py` | `tests/test_pattern_div_mix.py` |
| `oiler_maint_rerank` | 半开区间落油维护窗冲突剔除与重排 | `oiler_maint_rerank.service.rerank_around_maintenance` | `src/bowling_lane_rank/oiler_maint_rerank/service.py` | `tests/test_oiler_maint_rerank.py` |
| `alley_policy_vault` | 策略版本乐观锁发布、回滚与 `config_hash` 传播 | `POST /api/policy/publish` | `src/bowling_lane_rank/alley_policy_vault/service.py` | `tests/test_alley_policy_vault.py` |
| `lane_rank_log` | 排序凭据落盘与陈旧配置指纹拒绝 | `GET /api/receipts` | `src/bowling_lane_rank/lane_rank_log/service.py` | `tests/test_lane_rank_log.py` |
| `bowling_ndcg_eval` | NDCG/MRR/油型熵评测与空相关集保护 | `POST /api/eval/ndcg` | `src/bowling_lane_rank/bowling_ndcg_eval/service.py` | `tests/test_bowling_ndcg_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 落油维护窗口边界重叠 | 连续时段在边界分钟被重复计入或漏判 | 统一采用半开区间 `[start_min, end_min)` 判定交集 | `src/bowling_lane_rank/oiler_maint_rerank/service.py` | `tests/test_oiler_maint_rerank.py::TestOilerMaintRerank::test_half_open_adjacent_windows` |
| 油型比例取整总和偏差 | 各油型配额各自四舍五入后总数不等于 `top_k` | 采用最大余额法分配整型配额并断言总额守恒 | `src/bowling_lane_rank/pattern_div_mix/service.py` | `tests/test_pattern_div_mix.py::TestPatternDivMix::test_largest_remainder_conservation` |
| 并发提交过期策略版本 | 后到达的旧版本配置覆盖最新策略 | SQLite WAL 事务内校验 `expected_version` 乐观锁 | `src/bowling_lane_rank/alley_policy_vault/service.py` | `tests/test_alley_policy_vault.py::TestAlleyPolicyVault::test_stale_version_rejected` |
| 极端高/低分差 logits | 直接指数运算上溢为 `inf` 或下溢成 `0/0` | 先减去最大 logit 再计算 LogSumExp 与 Softmax | `src/bowling_lane_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py::TestLaneMatchRanker::test_extreme_logits_stability` |
| 大偏置与常数油膜序列 | 朴素平方和公式发生灾难性抵消或零方差除零 | Welford 单趟递推方差，将 `eps` 置于 `sqrt(var + eps)` 内 | `src/bowling_lane_rank/oilfilm_welford_norm/service.py` | `tests/test_oilfilm_welford_norm.py::TestOilfilmWelfordNorm::test_large_offset_and_constant_features` |
| 新铺球道读数一致但混入一次探头尖峰 | 均值/方差被单点拉高，正常球道 z 分数与匹配概率集体失真 | 中位数/MAD 稳健隔离，仅替换尖峰球道读数，其他球道对象原样透传、概率逐位不变 | `src/bowling_lane_rank/probe_guard_telemetry/service.py` | `tests/test_probe_guard_integration.py::TestSpikeIsolationEndToEnd::test_spike_leaves_other_lane_probabilities_bit_identical` |
| 一次性探头抖动 vs 持续油膜变薄 | 把噪声当磨损会误伤好球道，把磨损当噪声会漏掉磨损初兆 | 横截面尖峰走中位数替换；时序磨损须同时满足 Mann-Kendall $\tau$ 与 Theil-Sen 斜率阈值，孤立下探不降级 | `src/bowling_lane_rank/probe_guard_telemetry/service.py` | `tests/test_probe_guard_telemetry.py::TestWearTrendScreening::test_single_dip_amid_flat_readings_is_not_wear` |
| 尖峰批量过小或多数样本同偏 | 中位数击穿点不足导致误判真实漂移为噪声 | 批量小于 `min_spike_batch_size` 跳过；`max_spike_fraction` 限制单批改写数量 | `src/bowling_lane_rank/probe_guard_telemetry/service.py` | `tests/test_probe_guard_telemetry.py::TestRobustSpikeIsolation::test_majority_glitch_is_not_mass_rewritten` |
| 晚间联赛批量评分吞吐与内存 | 每请求反复建连/关连与无界进程内缓存推高尾时延和峰值内存 | 持久化 WAL 连接池 + RLock、有界 LRU 读缓存、流式批量与周期循环 GC | `src/bowling_lane_rank/alley_store.py`、`src/bowling_lane_rank/pipeline.py` | `tests/test_probe_guard_integration.py::TestBatchScoringSLO` |
| 空相关球道集离线评估 | 查询无可用相关球道时 NDCG 分母为零崩溃 | 显式返回 `NO_RELEVANT_LANES` 状态并隔离计数 | `src/bowling_lane_rank/bowling_ndcg_eval/service.py` | `tests/test_bowling_ndcg_eval.py::TestBowlingNdcgEval::test_empty_relevant_lanes_safe` |
| 变长球道列表拼批推理 | 拼批长度不同导致同一球道得分波动 | 推理态锁定单球道固定统计量与有效位置掩码 | `src/bowling_lane_rank/lane_match_ranker/service.py` | `tests/test_lane_match_ranker.py::TestLaneMatchRanker::test_batch_invariance_single_vs_batch` |
| 策略换版后复用旧打分缓存 | 油型配额或维护窗更新后仍读旧缓存 | 由 `config_hash` 驱动下游多阶段缓存失效检查 | `src/bowling_lane_rank/alley_policy_vault/service.py` | `tests/test_end_to_end.py::TestBowlingEndToEnd::test_policy_rotation_invalidates_downstream` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`alley_policy_vault` 每次发布必须递增 `policy_version` 并重算确定性 `config_hash`；`lane_match_ranker`、`oiler_maint_rerank` 与 `lane_rank_log` 持有的阶段快照若指纹不匹配则强制重算并拒绝陈旧写入。
- **批不变性与概率守恒**：对同一球手请求与同一组球道档案，单条调用与混合长度批量调用得分差严格低于 `1e-9`；校准后 Softmax 概率和恒等于 `1.0`；最大余额油型配额之和恒等于有效 `top_k`。
- **尖峰隔离不污染邻道**：稳健清洗只改写命中尖峰预算的读数，未命中球道返回同一对象实例，因此其 Welford z 分数与 Softmax 匹配概率相对无尖峰基线逐位相等；尖峰与磨损判定均在响应清单中给出原因码与量化依据。
- **磨损降级可审计**：降级只作用于 `effective_logit`，原始 `raw_logit` 原样保留；每条降级附 `kendall_tau`、Theil-Sen 斜率与扣罚幅度，一次性下探与历史不足均不降级。
- **晚间联赛批量 SLO**：批量路径复用单条策略快照与单个连接池连接，`bench` 子命令以同构双臂（仅 `pool_connections` 不同）证明吞吐高于基线、p95 尾时延与峰值内存不增长，且输出与基线逐球道一致；流式模式不缓冲结果并按固定节奏触发循环 GC，稳态工作内存不随批量线性增长。
- **存储故障安全回退**：当 SQLite 路径不可写或父路径为普通文件时，存储层返回显式诊断错误码并回退至内存受限快照，不静默丢弃错误。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线运行，零第三方包依赖，不访问外部数据库或远程模型权重。
- 已知非目标范围：不包含硬件级自动落油机 PLC 串口驱动与多球馆跨地域分布式共识复制。
