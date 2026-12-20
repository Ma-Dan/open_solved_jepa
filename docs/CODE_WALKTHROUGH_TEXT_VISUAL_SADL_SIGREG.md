# 代码机制解读：文本编码、对齐方式、VisualEncoder、ResNet18 / SADL 与 SIGReg

本文档整理 `open_solved_jepa` 当前实现中的核心机制，包括：

1. 文本如何通过冻结 SigLIP 编码，以及 `frame_align` 与 `platonic_intact` 的区别发生在哪一环；
2. 文本编码维度是否固定、文本长度是否影响维度；
3. `pooled text feature` 的具体计算过程；
4. `VisualEncoder` 的输入输出，以及 ResNet18 / SADL 各自负责什么；
5. `SIGReg` 的数学原理、代码实现与本项目中的作用。

对应代码位置：

- `src/dataset.py`：`SigLIPEmbedder`、`load_four_suite_corpus`、`LiberoMultiStrideDataset`
- `src/models.py`：`DualViewSpatialEncoder`、`StaticFrameAlignHead`、`CenteredTangentAlignHead`、`UnifiedPlatonicJEPA`
- `src/train.py`：三种模式（`visual_intact` / `frame_align` / `platonic_intact`）的训练分支
- `src/cka_losses.py`：`OfficialSADLRegularizer`、`tangent_hybrid_loss`、`linear_cka`
- `third_party/SADL/src/model/module.py`：官方 `SIGReg`、`MLP`、`Embedder`、`ARPredictor`、`IntentActionActor`
- `third_party/SADL/src/model/collapse_study/regularizers.py`：`CanonicalCapacityMatching`（SADL 的 CCM 实现）

---

## 一、文本如何编码，以及 static align 与 tangent align 的区别

### 1.1 文本编码流程

文本编码在 `src/dataset.py` 的 `SigLIPEmbedder` 中完成，使用**冻结的 SigLIP 文本编码器**：

```text
./models/siglip-base-patch16-224
```

流程：

1. `AutoProcessor` tokenization：
   - `padding="max_length"`
   - `truncation=True`
   - 最大长度 64
   - SigLIP pad token 为 `</s>`
2. 送入冻结的 `AutoModel.get_text_features`，得到文本特征；
3. L2 归一化并缓存：

```python
out = self.model.get_text_features(**inp)
if not torch.is_tensor(out):
    out = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[..., -1, :]
feats = F.normalize(out.float(), dim=-1).cpu()
```

文本编码器本身不参与训练，所有模式共用同一套冻结 SigLIP 文本 embedding。

#### 训练语料中的文本 embedding

`load_four_suite_corpus()` 中，对 40 个任务的基础指令编码：

```python
embs = siglip.encode_texts(texts_to_encode)
text_emb_map = {t: e for t, e in zip(texts_to_encode, embs)}
```

除基础任务指令外，还为速度增强编码了带前缀的指令：

- `slowly ...`
- `slow down and ...`
- `quickly ...`
- `fast, ...`

每个训练样本包含：

- `text_emb`：当前训练指令（可能带速度前缀）的 embedding；
- `base_text_emb`：原始任务指令的 embedding。

语料均值只从**基础任务指令**计算：

```python
base_embs = torch.stack([text_emb_map[ins] for ins in all_instructions], dim=0)
text_mean = base_embs.mean(dim=0).float()  # [768]
```

`text_mean` 会存入 checkpoint，作为 `platonic_intact` 中 `CenteredTangentAlignHead.e_mean` buffer。

#### 推理时文本使用

`live_jepa.py` / `eval_mujoco.py` 中：

```python
e_txt = siglip.encode_texts([task.language.strip()]).to(device)
act_chunk, z_t, m_t = model.act_direct(
    av, wr, proprio_norm, prev_chunk,
    mode=mode, e_siglip=e_txt,
)
```

即：文本始终以冻结 SigLIP 的 768 维 L2 归一化向量 `e_siglip` 进入模型。

---

### 1.2 Static Frame / Endpoint Align（`frame_align`）

实现：`src/models.py` 的 `StaticFrameAlignHead`，训练分支在 `src/train.py` 的 `mode == "frame_align"`。

文本被看成**静态目标帧 / 静态语义向量**。

文本映射到终点：

```python
z_goal_txt = text_to_endpoint(F.normalize(e_siglip))
m_t = z_goal_txt - z_t
```

同时视觉状态反向投影到文本空间：

```python
z_to_txt = project_state(z_t)  # state_to_text(z_t) 后 L2 normalize
```

训练损失中的文本/帧对齐项：

```python
loss_frame_cos = (1.0 - F.cosine_similarity(z_to_txt, F.normalize(txt_rep), dim=-1)).mean()
loss_frame_cka = 1.0 - linear_cka(z_seq[:, 0], base_txt)

m_frame, z_end_txt = model.frame_head.endpoint_intent(z_curr, txt_rep)
m_frame_scaled = m_frame / 5.0

loss_end_mse = F.mse_loss(
    model.frame_head.text_to_endpoint(F.normalize(base_txt)),
    z_goal.detach().float(),
)
```

总损失包含：

```text
loss_fwd
+ loss_reg
+ 1.5 * loss_frame_cos
+ 0.5 * loss_frame_cka
+ 0.5 * loss_end_mse
+ 1.0 * nll_lang
+ 0.25 * nll_local
```

其中 `loss_reg` 在 `frame_align` 下被减弱：

```python
sigreg_weight = 0.015   # 正常为 0.08
sadl_weight   = 0.0     # 正常为 0.08
```

特点：

- `z_t` 本身被拉向静态文本 embedding；
- `z_goal_txt` 被拉向视觉目标 `z_goal`；
- `m_t = z_goal_txt - z_t` 是“静态文本终点 − 当前状态”；
- 静态名词语义占比高，所有帧趋向同一个文本向量，容易压扁多物体几何与运动信息。

---

### 1.3 Centered Tangent Align（`platonic_intact`）

实现：`src/models.py` 的 `CenteredTangentAlignHead`，训练分支在 `src/train.py` 的 `mode == "platonic_intact"`。

文本不是静态终点，而是**切空间中的运动方向**。

#### 文本中心化

```python
def center_siglip(self, e_siglip):
    e = F.normalize(e_siglip.float(), dim=-1)
    return e - self.e_mean.unsqueeze(0)
```

- 先 L2 normalize；
- 减去训练语料均值 `e_mean`；
- 减均值后不再 normalize；
- 没有手写反义词模板，也没有 `W_lex`。

#### State-conditioned bilinear tangent head

```text
m_hat(z_t, u) = W_lin(e_c) + J_ψ(sg(z_t)) · P_sem(e_c)
```

代码：

```python
m_lin = self.text_linear(e_c)                  # [B, 256]
v_sem = self.sem_proj(e_c)                    # [B, 16]
jac = self.state_frame(z_in).view(-1, 256, 16)  # z_in = sg(z_t) 默认 detach
m_state = torch.bmm(jac, v_sem.unsqueeze(-1)).squeeze(-1)
m_hat = m_lin + m_state
```

其中：

- `text_linear`：`768 -> 256` 无 bias 线性映射；
- `sem_proj`：`768 -> 16` 低秩语义 fiber 投影；
- `state_frame`：以 `sg(z_t)` 为输入输出 `256 × 16` Jacobian frame；
- 对固定的 `z_t`，`m_hat` 对 `e_c` 严格线性。

#### 对齐目标：物理切向量 Δz

训练中：

```python
m_local = z_next - z_curr          # 物理局部切向量
m_goal  = (z_goal.detach() - z_curr) / 5.0
m_rev   = z_curr.detach() - z_next.detach()

txt_rep = txt[:, None, :].expand(B, tm1, -1).reshape(B * tm1, -1)
m_hat, v_sem = model.tangent_head(z_curr, txt_rep, detach_state=True)

t_dict = tangent_hybrid_loss(
    pred_m=m_hat,
    target_dz=m_local.detach(),
    sem_fiber=v_sem,
    w_cos=1.0,
    w_l1=2.0,
    w_norm=1.0,
    w_cka=0.6,
    w_pair=0.5,
)

nll_tan, _ = model.action_nll(z_curr.detach(), m_hat, a_prev, a_curr)
```

`tangent_hybrid_loss` 包含：

- cosine 方向对齐；
- Smooth L1 幅值对齐；
- norm 模长对齐；
- linear CKA 关系结构对齐（同时对 `sem_fiber` 计算）；
- 相邻样本差分 `pm - roll(pm)` 与 `dz - roll(dz)` 的 pairwise 对齐。

总损失：

```text
loss_fwd
+ loss_reg
+ 1.0 * nll_local
+ 0.6 * nll_goal
+ 0.4 * nll_rev
+ 1.0 * t_dict["loss"]
+ 1.0 * nll_tan
```

在 `platonic_intact` 中，`loss_reg` 使用完整权重：

```python
sigreg_weight = 0.08
sadl_weight   = 0.08
```

特点：

- 不把 `z_t` 本身拉向文本；
- `z_t` 物理流形由纯视觉动作 NLL + `loss_fwd` + SADL/SIGReg 塑造；
- 文本只通过 `m_hat` 作用于运动切向量，并与物理 `Δz` 对齐；
- `detach_state=True` 默认对 `z_t` 做 stop-gradient，避免文本目标反传破坏视觉状态几何；
- 中心化去掉静态名词成分后，文本差异主要对应运动方向/速度等语义差异。

---

### 1.4 三种模式对比总结

| 环节 | `visual_intact` | `frame_align` 静态帧对齐 | `platonic_intact` 中心切空间对齐 |
|---|---|---|---|
| 文本编码器 | 不使用文本 | 冻结 SigLIP 768D，L2 norm | 同左 |
| 文本预处理 | — | `normalize(e)` | `normalize(e) - e_mean` |
| 文本含义 | — | 静态终点 / 语义帧 | 切空间运动方向 |
| 核心 Head | 无文本 head | `StaticFrameAlignHead` | `CenteredTangentAlignHead` |
| `m_t` 形式 | `(z_goal - z_t) / 5` | `text_to_endpoint(e) - z_t` | `W_lin(e_c) + J_ψ(sg(z_t)) P_sem(e_c)` |
| 是否拉 `z_t` 向文本 | 否（用视觉 `z_goal`） | 是（cosine + CKA） | 否，只约束 `m_hat` |
| 对齐目标 | 视觉 goal latent | `z_t ↔ e`，`z_goal_txt ↔ z_goal` | `m_hat ↔ Δz = z_{t+τ} - z_t` |
| SADL/SIGReg | 完整 0.08 / 0.08 | 减弱 0.015 / 0.0 | 完整 0.08 / 0.08 |
| 推理 `act_direct` | `(z_goal - z_t) / 5` | `endpoint_intent(z_t, e) / 5` | `tangent_head(z_t, e)` |

一句话：

> 文本编码阶段三种模式完全一样（或 visual 模式不用文本）；区别发生在“文本 embedding 如何解码成 intent `m_t`”以及“用什么损失约束它”：`frame_align` 把 `z_t` 拉向静态文本并预测文本终点；`platonic_intact` 中心化文本后映射为 `z_t` 处切向量，并让其对齐真实物理位移 `Δz`。

---

## 二、文本编码维度是否相同，文本长度是否影响维度

**所有文本编码后的维度都一样，固定为 768 维；文本长度不影响输出维度，只影响 token 序列长度和语义值。**

### 2.1 固定输出维度

SigLIP-base-patch16-224 文本侧配置：

```text
vocab_size              = 32000
hidden_size             = 768
intermediate_size       = 3072
num_hidden_layers       = 12
num_attention_heads     = 12
max_position_embeddings = 64
projection_size         = 768（默认等于 hidden_size）
```

流程：

```text
input_ids:                [B, 64]
last_hidden_state:        [B, 64, 768]
pooled text feature:      [B, 768]
L2 normalized embedding:  [B, 768]
```

因此：

```text
1 条文本  -> [1, 768]
10 条文本 -> [10, 768]
N 条文本  -> [N, 768]
```

例如：

```text
"a cat"                                             -> 768 维
"put the bowl on the stove"                         -> 768 维
"hurry, rapidly open the middle drawer ..."         -> 768 维
```

维度不随文本长度、batch 大小变化。

### 2.2 文本长度的影响

- 短文本：用 pad token `</s>` padding 到 64；
- 长文本：truncation 截断到 64；
- 超过 64 token 的后缀被丢弃；
- 文本长度会改变最后一个 token 的 hidden state，从而改变 768 维向量的数值；但**不会改变维度**。

当前 LIBERO 指令都很短（通常远小于 64 token），基本不会触发截断。

### 2.3 不是 token-level 而是 pooled sentence-level

`SigLIPEmbedder` 使用的是 `get_text_features()` 返回的句子级 pooled 特征 `[B, 768]`，不是 token-level `last_hidden_state [B, 64, 768]`。

如果直接取 `last_hidden_state`，则输出是 `[B, 64, 768]`（每 token 一个 768 维向量）；但本仓库不这样使用。

---

## 三、Pooled text feature 如何计算

`pooled text feature` 不是 mean pooling，也不是 CLS token，而是 **SigLIP 文本 Transformer 最后一个 token 位置的 hidden state 经过线性 head** 得到。

### 3.1 完整计算流程

```text
input_ids [B, 64]
    ↓ token_embedding + position_embedding
embeddings [B, 64, 768]
    ↓ 12 层双向 Transformer encoder（无 causal mask）+ final_layer_norm
last_hidden_state [B, 64, 768]
    ↓ 取最后一个 token
last_hidden_state[:, -1, :]  -> [B, 768]
    ↓ text_model.head: Linear(768, 768) + bias
pooler_output [B, 768]
    ↓ SigLIPEmbedder 中 L2 normalize
e(u) [B, 768]
```

### 3.2 源码关键部分

SigLIP 文本模型前向（HuggingFace `modeling_siglip.py`）：

```python
hidden_states = self.embeddings(input_ids=input_ids, position_ids=position_ids)

# SigLIP 文本 encoder 是双向 attention，无 causal mask
attention_mask = create_bidirectional_mask(
    config=self.config,
    inputs_embeds=hidden_states,
    attention_mask=attention_mask,
)

encoder_outputs = self.encoder(
    inputs_embeds=hidden_states,
    attention_mask=attention_mask,
)

last_hidden_state = encoder_outputs.last_hidden_state
last_hidden_state = self.final_layer_norm(last_hidden_state)

# The model uses the last token's hidden state, which may be padding.
pooled_output = last_hidden_state[:, -1, :]
pooled_output = self.head(pooled_output)

return BaseModelOutputWithPooling(
    last_hidden_state=last_hidden_state,
    pooler_output=pooled_output,
)
```

本项目模型权重中对应参数：

```text
text_model.final_layer_norm.weight: [768]
text_model.final_layer_norm.bias:   [768]
text_model.head.weight:             [768, 768]
text_model.head.bias:               [768]
```

### 3.3 Last-token padding 说明

当前仓库使用：

```python
padding="max_length"
truncation=True
```

SigLIP pad token 是 `</s>`，且通常采用右侧 padding，因此对大多数短指令而言，序列最后一个位置（位置 63）往往是 padding 的 `</s>`。

HuggingFace 源码也明确指出：

```python
# The model uses the last token's hidden state, which may be padding.
pooled_output = last_hidden_state[:, -1, :]
```

SigLIP 预训练时即采用 `padding="max_length"` 的配置，因此推理时同样保持该 padding 方式；这也是为什么本仓库强调 `padding="max_length"`，而不是只传真实长度。

### 3.4 当前仓库归一化

`SigLIPEmbedder.encode_texts()` 拿到 `pooler_output` 后：

```python
out = self.model.get_text_features(**inp)
if not torch.is_tensor(out):
    out = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[..., -1, :]
feats = F.normalize(out.float(), dim=-1).cpu()
```

最终存入 `text_emb_map` 的是单位长度 768 维向量：

```text
e(u) ∈ R^768, ||e(u)||_2 = 1
```

后续：

- `frame_align` 直接使用 `e(u)`；
- `platonic_intact` 使用 `e_c = normalize(e(u)) - e_mean`。

---

## 四、VisualEncoder 的输入输出，以及 ResNet18 与 SADL 的分工

代码：`src/models.py` 的 `DualViewSpatialEncoder`。

### 4.1 输入

```python
agentview: [B, 3, 128, 128] 或 [B, T, 3, 128, 128]
wrist:     [B, 3, 128, 128] 或 [B, T, 3, 128, 128]
proprio:   [B, 12]          或 [B, T, 12]
```

- `agentview`：LIBERO 第三人称相机 RGB 128×128；
- `wrist`：腕部相机 `robot0_eye_in_hand_image` RGB 128×128；
- `proprio`：归一化后的 12 维本体感知：

```text
[eef_pos(3), gripper_qpos(2), joint_pos(7)] = 12 维
```

图像支持 uint8 或 float；内部处理：

```python
x = x / 255.0
x = (x - ImageNet_mean) / ImageNet_std  # mean/std 为 ImageNet 统计
```

### 4.2 前向结构

```text
agentview [B,3,128,128] ─┐
                          ├─ cat 成 [2B,3,128,128]
wrist     [B,3,128,128] ─┘
        ↓ ImageNet normalize
     ResNet18 features_only(out_indices=(2,3))
        ├─ f2: [2B,128,16,16]   (stride 8)
        └─ f3: [2B,256,8,8]     (stride 16)
```

#### f2 分支：空间关键点

```python
kp = SpatialSoftmax(16, 16)(Conv1x1(128 -> 64)(f2))  # [2B, 64*2] = [2B,128]
```

`SpatialSoftmax` 对每个通道的 16×16 网格做 softmax，得到期望坐标 `(x, y) ∈ [-1,1]^2`；64 个通道 × 2 坐标 = 128 维。

#### f3 分支：全局场景上下文

```python
ctx = f3.mean(dim=(-2, -1))  # [2B, 256]
```

#### 单相机特征

```text
per_camera = [kp(128), ctx(256)] = 384 维
```

两个相机共享 ResNet18 权重，一次前向得到：

```text
f_av: [B, 384]
f_wr: [B, 384]
```

#### proprio 分支

```text
proprio [B,12]
  → Linear(12,128)
  → LayerNorm(128)
  → GELU
  → Linear(128,128)
  → GELU
  → f_pr: [B,128]
```

#### 融合层

```python
concat([f_av(384), f_wr(384), f_pr(128)])  # 896 维
  → Linear(896, 512)
  → LayerNorm(512)
  → GELU
  → Linear(512, 256)
  → h_t: [B, 256]
```

### 4.3 输出

单帧输入：

```text
h_t: [B, 256]
```

带时间维输入 `[B, T, ...]` 时，先展平成 `B*T` 后前向，再 reshape 回来：

```text
h_seq: [B, T, 256]
```

在 `UnifiedPlatonicJEPA.encode_single / encode_sequence` 中，`h_t` 还会经过 projector：

```text
h_t [B,256]
  → projector MLP (SADL MLP, 256→1024 BatchNorm1d GELU→256)
  → z_t [B,256]
```

因此：

- `VisualEncoder` 直接输出 `h_t / h_seq`（256D）；
- 整个 JEPA encoder + projector 的最终 latent 是 `z_t / z_seq`（256D）；
- `h_t` 是融合后的感知特征，`z_t` 是 projector 投到潜空间后的 latent。

### 4.4 ResNet18 做了什么

ResNet18 是 `DualViewSpatialEncoder.trunk`，只作为视觉特征提取 backbone，不使用分类头：

```python
ResNet18(pretrained=ImageNet, features_only=True, out_indices=(2, 3))
```

作用：

1. 对两个相机的 128×128 图像提取多尺度特征；
2. 只保留两个 stage：
   - `f2`：stride 8，128 通道，16×16；
   - `f3`：stride 16，256 通道，8×8；
3. 不使用 ResNet18 的 layer4、avgpool 和 fc 分类层；
4. `f2` 经 `kp_reduce` + `SpatialSoftmax` 提取 64 个空间关键点期望坐标；
5. `f3` 经空间平均池化提取全局语义/场景上下文；
6. 两个相机共享同一套 ResNet18 参数，拼接 batch 一起前向；
7. 训练时 `pretrained_backbone=True` 会加载 ImageNet 预训练权重；加载已保存 checkpoint 时 `load_trained_model` 使用 `pretrained_backbone=False`（权重由 checkpoint 恢复）。

> ResNet18 负责：从像素中提取“哪里有什么物体/结构”的空间特征和全局场景特征；不负责动作输出、文本对齐或 latent 动力学。

### 4.5 SADL 做了什么

需要区分几个层面。严格说，`third_party/SADL/src/model/module.py` 同时提供 SADL 与 INTACT 的官方模块；在 `models.py` 和 `cka_losses.py` 中分别使用。

#### A. SADL Projector：`h_t → z_t`

`UnifiedPlatonicJEPA` 使用官方 `MLP` 作为 projector：

```python
self.projector = MLP(
    input_dim=256,
    hidden_dim=1024,
    output_dim=256,
    norm_fn=nn.BatchNorm1d,
)
```

结构：

```text
h_t [B,256]
  → Linear(256,1024)
  → BatchNorm1d(1024)
  → GELU
  → Linear(1024,256)
  → z_t [B,256]
```

作用：把 VisualEncoder 的感知特征 `h_t` 投影为 JEPA latent `z_t`。同样 `pred_proj` 也使用官方 `MLP` 将 `ARPredictor` 输出投影为下一帧 latent prediction。

#### B. SADL 防坍缩正则：`OfficialSADLRegularizer`

`src/cka_losses.py` 中封装官方 CCM：

```python
CanonicalCapacityMatching(
    SIGReg(knots=17, num_proj=1024),
    output_weight=sigreg_weight,
    bridge_weight=sadl_weight,
    ridge=1e-3,
    snr=9.0,
    mode="reference_excitation_free_energy",
    demand_alpha=0.5,
)
```

训练时：

```python
reg_dict = sadl_reg(h_seq, z_seq)
loss_reg = reg_dict["loss"]
```

其中：

- `SIGReg` 作为 output regularizer 约束 `z` 的分布接近各向同性高斯；
- CCM（Canonical Capacity Matching）计算 encoder `h` → projector `z` 通道的有限 SNR canonical capacity / excitation capacity；
- 在 `reference_excitation_free_energy` 模式下，用 SIGReg 输出健康度作为需求，检查上游 `h` 容量与 `h→z` 传输是否足够；不足时 bridge loss 激活。

权重：

| 模式 | `sigreg_weight` | `sadl_weight` |
|---|---:|---:|
| `platonic_intact` | 0.08 | 0.08 |
| `visual_intact` | 0.08 | 0.08 |
| `frame_align` | 0.015 | 0.0 |

#### C. 同一代码库中的 INTACT 模块

以下模块也来自官方 `SADL` 仓库的 `module.py`：

- `Embedder`：将 `5×7 = 35` 维 action chunk 编码为 256 维动作 embedding：
  ```text
  Conv1d(1×1) + Linear(35→1024) + SiLU + Linear(1024→256)
  ```
- `ARPredictor`：4 层 conditional Transformer，根据历史 `z` 帧和动作嵌入预测下一帧 latent；
- `IntentActionActor`：4-slot action head：
  ```text
  [z_t, m_t, z_t * m_t, A(a_{t-1})]
      → 三层 MLP
      → action chunk mean / log_std  [5×7]
  ```
  训练使用 Gaussian NLL + Smooth L1；推理用 `action_mean` 直接输出动作 chunk；
- `pred_proj`：将 predictor 输出投影回 latent 空间。

这些模块负责：

- latent 动力学预测 `z_t, a_t → z_{t+1}`；
- 动作历史编码；
- 基于 `z_t` 与 intent `m_t` 的动作生成。

### 4.6 整体流程总结

```text
agentview + wrist + proprio
        ↓
DualViewSpatialEncoder
  ├─ ResNet18 提取双视角图像特征 f2/f3
  ├─ SpatialSoftmax 从 f2 提取 64 个空间关键点
  ├─ mean pool 从 f3 提取全局上下文
  └─ 与 proprio MLP 拼接融合
        ↓
      h_t [B,256]
        ↓
SADL projector MLP (256→1024→256, BatchNorm1d)
        ↓
      z_t [B,256]
        ↓
SADL/INTACT predictor + IntentActionActor
        ↓
    动作 chunk [5,7]
```

- **ResNet18**：从图像中提取空间视觉特征；
- **SADL projector**：把视觉+proprio 特征投到 `z_t` latent；
- **SADL/SIGReg 正则**：防止 `h/z` 表征坍缩；
- **同代码库中的 INTACT 模块**：负责 latent 前向预测和基于 `z_t, m_t` 的动作生成。

---

## 五、SIGReg 详细解读

SIGReg 全称 **Sketch Isotropic Gaussian Regularizer**，实现位于 `third_party/SADL/src/model/module.py`。

它不是重构损失，也不是对比损失，而是通过随机投影匹配特征分布到各向同性高斯分布，防止表征坍缩。

### 5.1 要解决什么问题

JEPA 类训练中若只用预测损失，可能出现：

1. **常量坍缩**：所有样本 `z` 相同；
2. **低秩坍缩**：`z` 落在一个低维子空间；
3. **各向异性坍缩**：少数维度方差很大，其余维度无信息；
4. **均值主导**：共享均值占据大量能量，样本变化很少。

坍缩后 `z_{t+τ} - z_t` 没有信息，动作预测和切空间对齐都会失效。

### 5.2 数学原理：特征函数匹配

对随机变量 $x$，特征函数：

$$
\varphi_x(t) = \mathbb{E}[e^{itx}] = \mathbb{E}[\cos(tx)] + i\mathbb{E}[\sin(tx)]
$$

标准正态分布 $x \sim \mathcal{N}(0,1)$ 的特征函数：

$$
\varphi_{\mathcal{N}}(t) = e^{-t^2/2}
$$

因此若 $x \sim \mathcal{N}(0,1)$，则：

$$
\mathbb{E}[\cos(tx)] = e^{-t^2/2}, \qquad \mathbb{E}[\sin(tx)] = 0
$$

特征函数唯一确定分布；匹配所有 $t$ 即匹配分布。

对高维特征 $z \in \mathbb{R}^D$，随机采样 $K$ 个单位方向：

$$
w_k \sim \mathcal{N}(0, I_D), \quad \|w_k\|_2 = 1
$$

对每个方向做一维投影：

$$
x_{n,k} = w_k^\top z_n
$$

要求每个投影分布都接近 $\mathcal{N}(0,1)$。若随机方向覆盖所有方向，则整体 $z$ 接近各向同性高斯 $\mathcal{N}(0, I_D)$。

Sketch 目标近似为：

$$
L_{\text{SIGReg}} =
\frac{1}{T K}
\sum_{t_{\text{step}}=1}^{T}
\sum_{k=1}^{K}
\int_0^3
\left[
\left(\frac{1}{N}\sum_{n=1}^{N}\cos(t w_k^\top z_n) - e^{-t^2/2}\right)^2
+
\left(\frac{1}{N}\sum_{n=1}^{N}\sin(t w_k^\top z_n)\right)^2
\right] w(t)\,dt
$$

其中：

- $K$：随机投影方向数，默认 `num_proj=1024`；
- $t$：离散积分点，默认 `knots=17`，均匀分布在 $[0, 3]$；
- $w(t)$：梯形积分权重乘高斯窗口 $e^{-t^2/2}$；
- $N$：样本数；
- 最后乘 $N$ 抵消散射统计量随 batch 的缩放。

### 5.3 代码逐行解读

```python
class SIGReg(nn.Module):
    """Sketch Isotropic Gaussian Regularizer."""

    def __init__(self, knots: int = 17, num_proj: int = 1024) -> None:
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj: torch.Tensor) -> torch.Tensor:
        # Compute the statistic in fp32 so bf16 training remains numerically valid.
        proj32 = proj.float()
        directions = torch.randn(
            proj32.size(-1), self.num_proj, device=proj.device, dtype=torch.float32
        )
        directions = directions / directions.norm(p=2, dim=0).clamp_min(1e-8)
        x_t = (proj32 @ directions).unsqueeze(-1) * self.t
        error = (
            (x_t.cos().mean(-3) - self.phi).square()
            + x_t.sin().mean(-3).square()
        )
        statistic = (error @ self.weights) * proj32.size(-2)
        return statistic.mean().to(dtype=proj.dtype)
```

逐段说明：

1. `t = linspace(0, 3, 17)`：17 个积分节点；
2. `dt = 3 / (17 - 1) = 3/16`；
3. 梯形权重：两端 `dt`，中间 `2*dt`；
4. `window = exp(-t²/2)`：标准正态特征函数；
5. `phi = window`：目标 $\mathbb{E}[\cos(tx)]$；
6. `weights = trapezoid_weights * window`：带窗口的积分权重；
7. `proj32 = proj.float()`：强制 fp32，避免 bf16 autocast 数值问题；
8. `directions = randn(D, K)` 并逐列单位化：每次 forward 重新随机采样方向，无参数；
9. `proj32 @ directions`：得到 $K$ 个随机投影；
10. `.unsqueeze(-1) * self.t`：计算所有 $t$ 采样点的 $t \cdot w_k^\top z$；
    - 若输入 `proj` 为 `[T, B, D]`，则 `x_t` 为 `[T, B, K, 17]`；
11. `x_t.cos().mean(-3)`：对样本维 `B` 求平均得到经验 $\mathbb{E}[\cos(tx)]$；
12. 实部误差 + 虚部误差即特征函数匹配误差；
13. `error @ self.weights`：对 17 个 $t$ 积分点加权求和；
14. 乘 `B = proj32.size(-2)`：经验均值平方误差约按 $1/B$ 缩小，乘 $B$ 使损失尺度不随 batch 变化；
15. `.mean()` 对时间和投影方向求平均，返回标量 loss。

### 5.4 为什么能防坍缩

#### 常量坍缩

若所有样本 $z_n = c$，则对任意方向 $w$，$w^\top z_n = w^\top c$ 为常数。

若常数为 0：

$$
\mathbb{E}[\cos(t \cdot 0)] = 1 \ne e^{-t^2/2},\quad t > 0
$$

误差很大。

若常数非零，则 $\cos(tc), \sin(tc)$ 随 $t$ 振荡，也不匹配高斯特征函数。

#### 低秩坍缩

若 $z$ 只在少数几维变化，则对与变化子空间正交的随机方向 $w$，$w^\top z \approx 0$，投影分布方差为 0，无法匹配 $\mathcal{N}(0,1)$，会被惩罚。

#### 各向异性坍缩

若某些维度方差极大、其余为 0，则随机方向投影方差会依赖方向；SIGReg 对大量方向都要求标准正态，从而推动协方差接近单位阵。

#### 非高斯形状

匹配完整特征函数而非只匹配均值和方差，因此也会约束偏度、峰度、多峰等非高斯性。

### 5.5 在 CCM / SADL 中的位置

`OfficialSADLRegularizer` 中：

```python
self.ccm = CanonicalCapacityMatching(
    SIGReg(knots=17, num_proj=1024),
    output_weight=sigreg_weight,
    bridge_weight=sadl_weight,
    ridge=1e-3,
    snr=9.0,
    mode="reference_excitation_free_energy",
    demand_alpha=0.5,
)
```

调用方式：

```python
out = self.ccm(h_seq.float(), z_seq.float().transpose(0, 1))
```

- `SIGReg` 是 CCM 的 output regularizer，约束 `z` 的分布；
- CCM 对 `z` 调用 SIGReg 得到 `output_loss`，定义输出分布健康度 / 需求；
- CCM 同时计算 encoder `h` 的相对 excitation capacity 和 `h → z` 的有限 SNR canonical capacity；
- 当 `h` 容量或 `h→z` 通道容量不足以支撑 SIGReg 所要求的高斯输出需求时，bridge loss 激活；
- 这防止了“projector 输出看起来分布很好，但上游 encoder 已经坍缩”的作弊情况。

### 5.6 在本项目中的作用

在 `platonic_intact` 训练中：

```python
loss = (
    loss_fwd
    + loss_reg
    + 1.0 * nll_local
    + 0.6 * nll_goal
    + 0.4 * nll_rev
    + 1.0 * t_dict["loss"]
    + 1.0 * nll_tan
)
```

其中 `loss_reg` = SADL + SIGReg：

- 保持 `z_t` 高有效秩、各向同性、分布平滑；
- 使 `Δz_t = z_{t+τ} - z_t` 具有足够能量与区分度；
- 让文本切向量 `m_hat` 与物理切向量 `Δz` 有可用的对齐空间；
- 在 40 任务混合训练时防止 encoder 塌成任务无关常量或少数模式。

### 5.7 一句话总结

> SIGReg 是一个无参数分布正则项：对 `z` 做 1024 个随机单位方向投影，在 17 个 $t \in [0,3]$ 采样点上匹配经验特征函数 $\mathbb{E}[e^{it w^\top z}]$ 与标准正态特征函数 $e^{-t^2/2}$，推动 `z` 接近各向同性标准高斯分布，从而防止常量坍缩、低秩坍缩和各向异性坍缩；在本项目中作为 SADL/CCM 的 output regularizer 约束 projector 输出 `z`，再由 SADL bridge 约束 encoder `h → z` 通道保持足够容量。

---

## 附：关键代码索引

| 主题 | 代码位置 |
|---|---|
| SigLIP 文本编码与缓存 | `src/dataset.py` → `SigLIPEmbedder` |
| 训练语料文本 embedding / `text_mean` | `src/dataset.py` → `load_four_suite_corpus` |
| 多 stride 数据构造与 `text_emb` / `base_text_emb` | `src/dataset.py` → `LiberoMultiStrideDataset` |
| 双视角视觉编码器 | `src/models.py` → `DualViewSpatialEncoder` |
| 静态帧对齐 head | `src/models.py` → `StaticFrameAlignHead` |
| 中心切空间对齐 head | `src/models.py` → `CenteredTangentAlignHead` |
| 统一 JEPA 模型与 `act_direct` | `src/models.py` → `UnifiedPlatonicJEPA` |
| 三种模式训练分支 | `src/train.py` → `train_single_mode` |
| SIGReg 实现 | `third_party/SADL/src/model/module.py` → `SIGReg` |
| CCM / 容量匹配 | `third_party/SADL/src/model/collapse_study/regularizers.py` → `CanonicalCapacityMatching` |
| SADL/SIGReg 封装 | `src/cka_losses.py` → `OfficialSADLRegularizer` |
| 切空间混合对齐损失 | `src/cka_losses.py` → `tangent_hybrid_loss` |
| 动作/预测模块 | `third_party/SADL/src/model/module.py` → `MLP`, `Embedder`, `ARPredictor`, `IntentActionActor` |
