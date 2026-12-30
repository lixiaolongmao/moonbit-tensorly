# moonbit-tensorly 项目申报书

## 基本信息
- 项目名称：moonbit-tensorly：纯 MoonBit 多维张量分解与多重线性代数库（`lixiaolongmao/tensorly`）
- 参赛者：lixiaolongmao
- 联系方式：https://github.com/lixiaolongmao/moonbit-tensorly
- GitHub 仓库链接：https://github.com/lixiaolongmao/moonbit-tensorly（含 28 个有效 commits；GitHub Actions CI Run 52773211828 全绿）
- mooncakes.io 在线包：https://mooncakes.io/docs/lixiaolongmao/tensorly（`moon add lixiaolongmao/tensorly@0.2.3`，已实测在线安装）
- 项目方向：MoonBit 科学计算基础库 / 多重线性代数基础设施
- 是否为移植项目：是（洁净室移植自 TensorLy，BSD-3-Clause）

## 项目简介
`moonbit-tensorly` 以纯 MoonBit 洁净室实现 TensorLy 的核心多重线性代数与五大张量分解族，面向科学计算、化学计量、传感信号处理、模型压缩及 Web/Wasm-GC 开发者。全库零外部依赖且不含平台 `@math.` 超越函数调用，支持任意阶 N 维 `Tensor`、通用缩并、CP/PARAFAC、缺失值掩码补全、非负 CP、Tucker（HOSVD/HOOI）、非负 Tucker、Tensor-Train、精确匈牙利匹配同余系数、严格编码/格式解析、独立审计证书及离线 SVG/HTML5 报告，跨 `js`/`wasm-gc`/`native` 三后端逐字节一致。

## 通用性说明
- 抽象出可复用的底层原语（`Tensor`、`unfold`/`fold`、`mode_dot`、`tensordot`、`outer_product`、`kronecker`、`khatri_rao`、`mttkrp`、`svd_thin`、`qr_thin`、`sym_eigen`、`congruence_coefficient`）与免展开压缩空间算子，供下游数值库、浏览器 Wasm-GC 工具和 CLI 流水线复用，而非单一场景微工具。
- 生态查重：截至 2026-12-29 检索 `mooncakes.io`（5,021 包）及 GitHub `language:MoonBit`，未见多维张量分解专用包；相邻包 `moonbitstack/moonvec@0.2.7` 侧重 N 维数组与二维线代，`L1r0gn/NMFlib@0.1.6` 仅覆盖二维 NMF，`walkzzz/torch.mbt`、`erzhuzi259/MoonTensorContract` 分别聚焦自动微分与缩并规划，定位互补。

## 预期使用场景
1. **浏览器 Wasm-GC 端侧光谱与高光谱分解**：工程师导入荧光 EEM 或 12×10×8 高光谱立方体（含 UTF-16 LE BOM 及 `V`/`mV` 单位），调用 `parse_tensor_bytes`、`non_negative_parafac`、`non_negative_tucker`、`congruence_coefficient` 与 `render_decomposition_svg` 完成组分分解与审计。
2. **CLI 批处理、缺失传感补全与 CI 门禁**：团队通过 `tools/tensorly.cjs` 执行 `cp`/`ncp`/`tucker`/`ntucker`/`complete`/`tt`/`tt-round` 压缩补全与 `audit`/`diff` 门禁，借助退出码（`0`/`2`/`3`）和 `--out --exclusive` 原子写接入 CI。
3. **上游基础库集成**：模型压缩或降阶应用通过 `moon add lixiaolongmao/tensorly@0.2.3` 复用 `tensordot`、五大分解族、免展开 `cp_norm`/`tucker_norm`/`tt_norm` 及独立审计证书（见 `examples/public_consumer`）。

## 核心功能范围
- 多重线代核：`Tensor::from_array`、`unfold`/`fold`、`mode_dot`/`multi_mode_dot`、`tensordot`、`outer_product`、`kronecker`、`khatri_rao`、`mttkrp`、`qr_thin`、`svd_thin`、`truncated_svd`、`sym_eigen`、`solve_linear`、`solve_regularized_or_pinv`；
- 五大分解族与压缩空间算子：`parafac_als`、`parafac_als_masked`（缺失值补全）、`non_negative_parafac`（HALS）、`cp_sort_components`、`cp_norm`/`cp_inner`/`cp_mode_dot`、`congruence_coefficient`；`hosvd`、`tucker_hooi`、`tucker_energy_ranks`、`non_negative_tucker`（HALS+FISTA）、`tucker_norm`/`tucker_inner`/`tucker_mode_dot`；`tt_svd`、`tt_round`、`tt_norm`/`tt_inner`/`tt_add`；
- Fail-closed I/O：`parse_tensor_bytes`（16 MiB 上限，支持 UTF-8/BOM、UTF-16 LE/BE BOM，拒非法编码与 NUL）及 `.tns`/RFC 8259 `.json` 解析（拒重复指令/键/形状冲突，往返规范化 SI 单位）；
- 审计与交付：五类独立审计 `audit_cp`/`audit_cp_masked`/`audit_tucker`/`audit_non_negative_tucker`/`audit_tt`（10 项篡改负控）、离线 SVG/HTML5、`cmd/` 4 程序、10 夹具、`tools/tensorly.cjs`（13 子命令、44 项 CLI 测试）；
- 验证质量：在 `moonc >= 1.0.0-rc3` 下 97 项单测（含 8 个 `README.mbt.md` 示例、1D/2D/4D/5D 覆盖）三后端 debug 与 `--release` 双模式 `--deny-warn` 全过，10/10 变异包拒绝；独立 `verification/verify_oracle.py`（核心 `< 1e-10`～`< 1e-13`、缺失补全 `1.78e-12`、单位漂移 `7.92e-17`、三后端一致）与 CI 上游 `verification/verify_tensorly.py`（CP/NCP 因子同余 `1.000000`）；
- 非目标边界：v0.2.3 不含 GPU 自动微分、十亿级稀疏 CSF 存储核或桌面 GUI；详见 `VALIDATION.md` 与 `SOURCES.md`。

## 移植或参考说明
- 原项目名称：TensorLy（https://github.com/tensorly/tensorly，BSD-3-Clause）
- 本项目许可证：Apache-2.0（逐字节 OSI 原文，`NOTICE` 保留上游逐字版权、BSD-3-Clause 全文与非背书声明）

与原项目相比的简化与 MoonBit 化重新设计：
- 采用 MoonBit 1.0 `moon.mod`/`moon.pkg`、抽象结构体与 `Result[T, TensorError]` 显式错误处理，非测试代码零 `.unwrap()`/`panic()`/`abort()`/`_ => ()`；
- 剥离 Python 多后端动态分发与 C/LAPACK FFI，纯 IEEE-754 实现全部核心算子（零 `@math.` 跨平台漂移），保证 Linux/Windows 三后端逐字节一致；
- 补齐严格字节与 RFC 8259 解码、物理单位缩放不变性校验、独立防篡改审计证书及离线 SVG/HTML5 与 CLI 接口；
- 对 GPU、自动微分与分布式扩展明确划为非目标边界并 fail-closed 报错，不静默降级。
