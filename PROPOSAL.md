# moonbit-tensorly 项目申报书

## 基本信息
- 项目名称：moonbit-tensorly：纯 MoonBit 多维张量分解与多重线性代数库（`lixiaolongmao/tensorly`）
- 参赛者：lixiaolongmao
- 联系方式：https://github.com/lixiaolongmao/moonbit-tensorly
- GitHub 仓库链接：https://github.com/lixiaolongmao/moonbit-tensorly（含 21 个有效 commits，无空提交或凑数拆分；GitHub Actions CI Run 52546176721 全绿）
- mooncakes.io 在线包：https://mooncakes.io/docs/lixiaolongmao/tensorly（`moon add lixiaolongmao/tensorly@0.2.0`，已发布验证）
- 项目方向：MoonBit 科学计算基础库 / 多重线性代数基础设施
- 是否为移植项目：是（洁净室移植自 TensorLy，BSD-3-Clause）

## 项目简介
`moonbit-tensorly` 将 TensorLy 的核心多重线性代数与多路张量分解能力以纯 MoonBit 洁净室实现，面向科学计算、化学计量、传感信号处理、模型压缩及 Web/Wasm-GC 开发者。提供 N 维 `Tensor`、mode 展开/折叠与通用多轴缩并 `tensordot`、纯 MoonBit SVD/QR/对称特征值核、CP/PARAFAC、缺失值掩码补全、非负 CP（HALS）、Tucker（HOSVD/HOOI）、非负 Tucker（HALS+FISTA）、Tensor-Train（TT-SVD/TT-Rounding）、精确匈牙利匹配 Tucker 同余系数、fail-closed 字节/文本/JSON 解析、独立审计证书及离线 SVG/HTML5 报告，零第三方运行时依赖，支持 `js`/`wasm-gc`/`native` 三后端。

## 通用性说明
- 本库抽象出可复用的多重线性代数底层原语（`Tensor`、`unfold`/`fold`、`mode_dot`、`tensordot`、`outer_product`、`kronecker`、`khatri_rao`、`mttkrp`、`svd_thin`、`qr_thin`、`sym_eigen`、`congruence_coefficient`）、五大张量分解族及免展开压缩核空间内积/范数，可被下游 MoonBit 数值库、浏览器 Wasm-GC 应用与 CLI 流水线复用，而非单一场景微工具。
- 生态查重：截至 2026-12-29 检索 `mooncakes.io`（5,021 个包）及 GitHub `language:MoonBit`，未见多维张量分解（CP/Tucker/TT/掩码补全）专用包。相邻包 `moonbitstack/moonvec@0.2.7` 提供 N 维数组与二维线代而不含多路分解；`L1r0gn/NMFlib@0.1.6` 仅覆盖二维 NMF；GitHub 仓 `walkzzz/torch.mbt`、`erzhuzi259/MoonTensorContract` 分别侧重自动微分与缩并规划，定位互补。

## 预期使用场景
1. **浏览器 Wasm-GC 端侧光谱与高光谱分解**：分析化学或遥感工程师在浏览器导入三维荧光 EEM 或 12×10×8 高光谱立方体（含 UTF-16 LE BOM 及 `V`/`mV` 单位文件），调用 `parse_tensor_bytes`、`non_negative_parafac`、`non_negative_tucker` 与 `render_decomposition_svg` 完成端侧组分分解、同余匹配与误差审计。
2. **CLI 批处理、缺失传感补全与 CI 数值门禁**：数据工程团队通过 `tools/tensorly.cjs` 对多维传感张量批量执行 `cp`/`ncp`/`tucker`/`ntucker`/`complete`/`tt`/`tt-round` 压缩补全及 `audit`/`diff` 门禁，借助退出码（`0`/`2`/`3`）与 `--out --exclusive` 原子写入接入自动化流水线。
3. **上游基础库集成**：模型压缩或时空场降阶应用通过 `moon add lixiaolongmao/tensorly@0.2.0` 复用 `tensordot`、`tucker_hooi`、`non_negative_tucker`、`parafac_als_masked`、`tt_svd`、`tt_round`、免展开 `cp_norm`/`tucker_norm`/`tt_norm` 及独立审计证书（见 `examples/public_consumer`）。

## 核心功能范围
- N 维 C-order `Tensor::from_array`、`unfold`/`fold`、`mode_dot`/`multi_mode_dot`、`tensordot`、`outer_product`、`kronecker`、`khatri_rao`、`mttkrp`；
- 纯 MoonBit 线代核：Householder `qr_thin`、QR 预处理单边 Jacobi `svd_thin`、`truncated_svd`、`sym_eigen`、`solve_linear` 及纯 IEEE-754 `nth_root`；
- CP/PARAFAC `parafac_als`、`cp_sort_components`、免展开 `cp_norm`/`cp_inner`/`cp_mode_dot`、缺失值掩码补全 `parafac_als_masked`、非负 CP `non_negative_parafac`（HALS）与精确匈牙利匹配 `congruence_coefficient`；
- Tucker `hosvd`、`tucker_hooi`、`tucker_energy_ranks`、非负 Tucker `non_negative_tucker`（HALS 因子 + 自适应重启 FISTA 核求解）与免展开 `tucker_norm`/`tucker_inner`/`tucker_mode_dot`；
- Tensor-Train `tt_svd`、`tt_round`、免展开 `tt_norm`/`tt_inner`/`tt_add`；
- 严格字节解码 `parse_tensor_bytes`（16 MiB 上限，支持 UTF-8/BOM、UTF-16 LE/BE BOM，拒非法编码与 NUL）及严格 `.tns`/RFC 8259 `.json` 解析（拒重复指令/重复键/形状冲突，往返规范化 SI 单位）；
- 五类独立审计 `audit_cp`/`audit_cp_masked`/`audit_tucker`/`audit_non_negative_tucker`/`audit_tt`（含 10 项篡改负对照测试）、离线 SVG/HTML5 报告、`cmd/` 4 程序、10 夹具、`tools/tensorly.cjs`（13 子命令、44 项 CLI 测试）；
- 独立 NumPy/SciPy 对照 `verification/verify_oracle.py`（核心精度 `< 1e-10`～`< 1e-13`，缺失值补全 `1.78e-12`，单位漂移 `7.92e-17`，三后端逐字节一致）及 CI 上游直连 `verification/verify_tensorly.py`；
- 94 项单元测试（含 8 个 `README.mbt.md` 示例）三后端 `--deny-warn` 全过，`tools/ci-package.py` 拦截 9/9 恶意 ZIP 变异；
- 规范外非目标边界：v0.2.0 不含 GPU/PyTorch 自动微分、十亿级稀疏 CSF 存储核或桌面 GUI；详见 `VALIDATION.md` 与 `SOURCES.md`。

## 移植或参考说明
- 原项目名称：TensorLy
- 原项目链接：https://github.com/tensorly/tensorly
- 原项目许可证：BSD-3-Clause
- 本项目许可证：Apache-2.0（逐字节 OSI 原文，并在 `NOTICE` 保留上游版权声明）

与原项目相比，本项目做了以下简化和重新设计：
- 采用 MoonBit 1.0 `moon.mod`/`moon.pkg`、抽象结构体与 `Result[T, TensorError]` 显式错误处理，非测试代码零 `.unwrap()`/`panic()`/`abort()`/`_ => ()`；
- 剥离 Python 多后端动态分发与 C/LAPACK FFI，纯 MoonBit IEEE-754 实现全部线代与张量分解核，保障 Linux/Windows 三后端逐字节一致；
- 新增严格字节与 RFC 8259 解码、物理单位缩放不变性校验、独立防篡改审计证书及离线 SVG/HTML5 与 CLI 交付接口；
- 对 GPU、自动微分与分布式扩展明确划为非目标边界并 fail-closed 报错，不静默降级。
