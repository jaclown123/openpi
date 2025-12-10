# Quick Start: OpenPI Quantization

## 最简单的用法

### 1. 全局 INT8 量化（推荐起点）

```python
from openpi.models import pi0_config
from openpi.models.quantization import QuantConfig

config = pi0_config.Pi0Config(
    action_dim=32,
    action_horizon=50,
    quant_config=QuantConfig(enable=True, dtype="int8")
)

model = config.create(jax.random.key(0))
# 或从 checkpoint 加载
model = config.load(checkpoint_params)
```

**效果**: ~3.5x 内存压缩，<2% 精度损失

---

## 常用配置模板

### 2. 只量化 MLP 层（保守）

```python
quant_config=QuantConfig(
    enable=True,
    dtype="int8",
    layer_name_patterns=["*mlp*"],
)
```

### 3. 针对 Gemma MLP（生产推荐）⭐

```python
quant_config=QuantConfig(
    enable=True,
    dtype="int8",
    layer_name_patterns=[
        "*.mlp.gate_proj",
        "*.mlp.up_proj", 
        "*.mlp.down_proj",
    ],
    exclude_layer_patterns=["*.embed*", "*.lm_head*"],
)
```

**效果**: 30-40% 内存节省，<2% 精度影响

### 4. INT4 激进压缩

```python
quant_config=QuantConfig(
    enable=True,
    dtype="int4",  # 4-bit
    layer_name_patterns=["*mlp*"],
)
```

**效果**: ~6x 压缩，5-15% 精度损失

---

## 快速测试

```bash
# 运行单元测试
uv run python test_quantization_unit.py

# 查看示例
python examples/quantization_example.py
python examples/quantization_advanced_example.py
```

---

## 三个关键参数

1. **`dtype`**: `"int4"` | `"int8"` | `"int16"`
   - int8 是推荐起点

2. **`layer_name_patterns`**: 匹配层名（glob 模式）
   - `["*mlp*"]` → 只量化 MLP
   - `["*action*"]` → 只量化 action 相关层

3. **`exclude_layer_patterns`**: 排除层（优先级最高）
   - `["*.embed*", "*out*"]` → 保持 embedding 和输出层为浮点

---

## 调试技巧

检查哪些层会被量化：
```python
qcfg = QuantConfig(enable=True, dtype="int8", layer_name_patterns=["*mlp*"])

# 测试层名
qcfg.should_quantize_layer("model.mlp.fc1")  # True
qcfg.should_quantize_layer("model.embed")    # False
```

查看量化日志：
```python
# 创建模型时会输出：
# "Quantizing layer 'action_time_mlp_in' with int8 (8-bit)"
```

---

## 完整文档

详见 `docs/quantization.md`
