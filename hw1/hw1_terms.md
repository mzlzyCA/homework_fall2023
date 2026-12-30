# HW1 参数与维度速查

## 一、手动调参项

| 参数 | 含义 | 常用值 | 调参建议 |
| --- | --- | --- | --- |
| `env_name` | 训练环境 | `Ant-v4`、`HalfCheetah-v4`、`Hopper-v4`、`Walker2d-v4` | 换任务时改 |
| `n_iter` | 外层迭代轮数 | BC 为 1，DAgger 为 10 | DAgger 太小学不好 |
| `batch_size` | DAgger 每轮至少采多少 transition | 1000 | 影响每轮新增数据量 |
| `train_batch_size` | 每次梯度更新抽多少 transition | 100 | 太大占内存，太小训练慢 |
| `eval_batch_size` | 评估时至少采多少 transition | 1000 | 越大评估越稳定 |
| `num_agent_train_steps_per_iter` | 每轮做多少次梯度更新 | 1000 | 影响每轮训练强度 |
| `ep_len` | 单条 trajectory 最大长度 | 1000 或环境默认 | 调小可加速调试 |
| `max_replay_buffer_size` | buffer 最多存多少 transition | 1000000 | 一般不用改 |
| `n_layers` | MLP 隐藏层层数 | 2 | 增大可能更强，也更容易过拟合 |
| `size` | 每层隐藏层宽度 | 64 | 同 `n_layers` |
| `learning_rate` | Adam 学习率 | 5e-3 | 过大训练震荡，过小收敛慢 |
| `video_log_freq` | 每隔几轮录视频 | 5 或 1 | 调 1 每轮录视频 |
| `scalar_log_freq` | 每隔几轮记录指标 | 1 | 调 1 每轮记录 |
| `seed` | 随机种子 | 1 | 对比实验时保持固定 |
| `no_gpu` | 是否禁用 GPU | `False` | 本地无 GPU 时可 `True` |
| `which_gpu` | 使用哪张 GPU | 0 | 多卡机器上选择 |
| `do_dagger` | 是否启用 DAgger | BC 为 `False`，DAgger 为 `True` | 关键开关 |
| `save_params` | 是否保存策略参数 | `False` 或 `True` | 需要提交权重时打开 |
| `expert_policy_file` | 专家策略文件路径 | 对应环境 experts 文件 | 换环境时改 |
| `expert_data` | 专家演示数据路径 | 对应环境 expert_data 文件 | 换环境时改 |
| `exp_name` | 实验名称 | `bc_ant`、`dagger_ant` | 用于区分日志 |

## 二、内部推导量

按执行顺序排列：

| 量 | 推导关系 | 含义 | 采样阶段 |
| --- | --- | --- | --- |
| `max_path_length` | `max_path_length = ep_len`；若 `ep_len is None`，则取 `env.spec.max_episode_steps` | 单条 trajectory 最大步数 | 环境采样参数 |
| `min_timesteps_per_batch` | `min_timesteps_per_batch = batch_size` | 本轮至少采多少 transition | 环境采样 |
| `T` | 单条 trajectory 实际执行步数，`T <= max_path_length` | 一条 path 的实际长度 | 环境采样 |
| `timesteps_this_batch` | 多条 path 的 `T` 累加 | 本轮已采 transition 数 | 环境采样 |
| `envsteps_this_batch` | `envsteps_this_batch = timesteps_this_batch` | 本轮实际采了多少 transition | 环境采样 |
| `total_envsteps` | `total_envsteps += envsteps_this_batch` | 训练全程累计环境步数 | 环境采样统计 |
| `len(replay_buffer)` | 等于 buffer 中 transition 总数，受 `max_replay_buffer_size` 限制 | buffer 当前样本数 | buffer 采样前置 |
| `indices` | 从 `len(replay_buffer)` 中随机排列后取前 `train_batch_size` 个 | 训练样本索引 | buffer 采样 |
| `ob_batch` | `ob_batch = replay_buffer.obs[indices]`，形状 `(train_batch_size, ob_dim)` | 训练 observation batch | buffer 采样 |
| `ac_batch` | `ac_batch = replay_buffer.acs[indices]`，形状 `(train_batch_size, ac_dim)` | 训练 action batch | buffer 采样 |
| `ob_dim` | 从环境 `observation_space` 得到 | 单个 observation 维度 | 环境定义 |
| `ac_dim` | 从环境 `action_space` 得到 | 单个 action 维度 | 环境定义 |
| `mean` | `mean_net(ob_batch)`，形状 `(train_batch_size, ac_dim)` | 高斯策略均值 | 模型前向 |
| `std` | `exp(clamp(logstd, -20, 2))`，形状 `(ac_dim,)` | 高斯策略标准差 | 模型前向 |
| `log_prob` | `dist.log_prob(ac_batch)`，形状 `(train_batch_size, ac_dim)` | 每条 transition 各动作维度对数概率 | 损失计算 |
| `loss` | `-log_prob.sum(dim=-1).mean()` | 标量训练损失 | 损失计算 |
| `reward` | 从 `env.step(ac)` 得到，单条 path 形状 `(T,)` | 每个时间步奖励 | 环境采样 |
| `terminal` | 由 `done or steps >= max_path_length` 得到，单条 path 形状 `(T,)` | 每个时间步是否结束 | 环境采样 |

## 三、数据维度速查

| 数据 | 形状 |
| --- | --- |
| 单条 trajectory 的 observation | `(T, ob_dim)` |
| 单条 trajectory 的 action | `(T, ac_dim)` |
| replay buffer 合并后的 observations | `(total_timesteps, ob_dim)` |
| replay buffer 合并后的 actions | `(total_timesteps, ac_dim)` |
| 训练 batch 的 observations | `(train_batch_size, ob_dim)` |
| 训练 batch 的 actions | `(train_batch_size, ac_dim)` |
| `mean_net` 输出 | `(batch_size, ac_dim)` |
| `self.logstd` | `(ac_dim,)` |
| `dist.log_prob(actions)` | `(batch_size, ac_dim)` |
| `dist.log_prob(actions).sum(dim=-1)` | `(batch_size,)` |
| loss | scalar |

## 四、执行关系公式

```text
ep_len
  → max_path_length

batch_size
  → min_timesteps_per_batch

每轮：
  while timesteps_this_batch < batch_size:
      path 长度 T <= max_path_length
      timesteps_this_batch += T

  envsteps_this_batch = timesteps_this_batch
  total_envsteps += envsteps_this_batch

  buffer 总 transition 数 <= max_replay_buffer_size

  repeat num_agent_train_steps_per_iter 次：
      从 buffer 抽 train_batch_size 条
      更新模型
```
