# 保龄球馆球道精排与油型打散及落油维护窗重排引擎 规格契约

## 1. 数据结构与字段契约

### 1.1 球手预约请求 (`BowlerContext`)
- `request_id: str`：唯一请求标识
- `bowler_style: str`：`"stroker" | "cranker" | "tweener"`
- `rev_rate_rpm: float`：球手转速，有效范围 `[80.0, 650.0]`
- `ball_speed_mph: float`：球速，有效范围 `[9.0, 24.0]`
- `preferred_pattern: str`：偏好油型（`"house_shot" | "sport_flat" | "short_35ft" | "long_45ft"`）
- `session_start_min: int` / `session_end_min: int`：预约时段半开区间 `[session_start_min, session_end_min)`，须满足 `0 <= start < end`

### 1.2 球道油膜特征向量 (`OilProfile`)
- 4 维连续数值特征：`[head_units, midlane_ratio, backend_friction, topography_tilt]`
- 标准化公式（Welford 单趟递推）：
  - $\delta = x_i - \mu_{i-1}$
  - $\mu_i = \mu_{i-1} + \delta / i$
  - $M_{2,i} = M_{2,i-1} + \delta \cdot (x_i - \mu_i)$
  - $\sigma^2 = M_{2,N} / \max(N, 1)$
  - $z = (x - \mu) / \sqrt{\sigma^2 + \varepsilon}$，其中 $\varepsilon = 10^{-8}$

### 1.3 精排打分与概率校准 (`LaneScore`)
- 平移稳定 LogSumExp：
  - $m = \max_j (l_j / T)$
  - $\text{LSE}(l / T) = m + \ln \sum_j \exp(l_j / T - m)$
  - $p_i = \exp(l_i / T - \text{LSE}(l / T))$
- 数值误差容限：相对高精度参考基线绝对误差 $\le 10^{-9}$；单条推理与拼批推理结果最大差值 $< 10^{-6}$。

### 1.4 区间、配额与版本指纹不变量
- 维护窗碰撞判定：`max(req_start, maint_start) < min(req_end, maint_end)`（严格半开区间 `[start, end)`）。
- 最大余额配额守恒：对有效槽位总数 $K$ 与各油型权重 $w_p$，先分配 $\lfloor K \cdot w_p / \sum w \rfloor$，剩余槽位按小数余额降序逐一补齐，保证 $\sum_p q_p = K$。
- 配置指纹：`config_hash = sha256(canonical_json(policy_payload))[:16]`。

## 2. 退化与错误原因码
| 原因码 | 触发条件 | 处理策略 |
|---|---|---|
| `INVALID_TIME_WINDOW` | `session_end_min <= session_start_min` 或负值 | 拒绝排位并返回结构化校验错误 |
| `ZERO_VARIANCE_FEATURE` | 油膜特征组方差为 `0.0` | 由 $\varepsilon$ 护栏输出稳定 `0.0` 标准化值并记录告警码 |
| `MAINT_WINDOW_CONFLICT` | 球道落油/摆瓶维护半开窗与预约时段相交 | 从最终排位剔除并写入原因码列表 |
| `STALE_POLICY_VERSION` | 策略提交 `expected_version != current_version` | SQLite 事务回滚并抛出乐观锁冲突异常 |
| `STALE_CONFIG_HASH` | 下游计算阶段持有的 `config_hash` 与金库当前值不一致 | 拒绝复用旧缓存，强制重算或拒绝落盘 |
| `NO_RELEVANT_LANES` | 评估样本中正相关球道集合为空 | 返回 `ndcg=0.0` 并单独统计空集数量 |
| `STORE_UNWRITABLE_FALLBACK` | 数据库路径不可写或父节点为普通文件 | 记录退化告警码并切换内存只读回退视图 |
