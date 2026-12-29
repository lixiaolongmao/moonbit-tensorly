# moonbit-tensorly 项目申报书

## 基本信息
- 项目名称：moonbit-tensorly：纯 MoonBit 多维张量分解与多重线性代数库（`lixiaolongmao/tensorly`）
- 参赛者：lixiaolongmao
- 联系方式：https://github.com/lixiaolongmao/moonbit-tensorly
- GitHub 仓库链接：https://github.com/lixiaolongmao/moonbit-tensorly（含 17 个有效 commits，无空提交或凑数拆分；GitHub Actions CI Run 52542362490 全绿）
- mooncakes.io 在线包：https://mooncakes.io/docs/lixiaolongmao/tensorly（`moon add lixiaolongmao/tensorly@0.1.0`，已发布验证）
- 项目方向：MoonBit 科学计算基础库 / 多重线性代数基础设施
- 是否为移植项目：是（洁净室移植自 TensorLy，BSD-3-Clause）

## 项目简介
`moonbit-tensorly` 将 TensorLy 的核心多重线性代数与多路张量分解能力以纯 MoonBit 洁净室实现，面向科学计算、化学计量、传感信号处理、模型压缩及 Web/Wasm-GC 开发者。提供 N 维 `Tensor`、mode 展开/折叠与 mode-n 乘积、纯 MoonBit SVD/QR/对称特征值核、CP/PARAFAC、非负 CP（HALS）、Tucker（HOSVD/HOOI）、Tensor-Train（TT-SVD/TT-Rounding）、fail-closed 字节/文本/JSON 解析、独立审计证书及离线 SVG/HTML5 报告，零第三方运行时依赖，支持 `js`/`wasm-gc`/`native` 三后端。

## 通用性说明
- 本库抽象出可复用的多重线性代数底层原语（`Tensor`、`unfold`/`fold`、`mode_dot`、`kronecker`、`khatri_rao`、`mttkrp`、`svd_thin`、`qr_thin`、`sym_eigen`）及 CP/Tucker/TT 三大分解族，可被下游 MoonBit 数值库、浏览器 Wasm-GC 应用与 CLI 流水线复用，而非单一场景微工具。
- 生态查重：截至 2026-12-29 检索 `mooncakes.io`（5,021 个包）及 GitHub `language:MoonBit`，未见多维张量分解（CP/Tucker/TT）专用包。相邻包 `moonbitstack/moonvec@0.2.7` 提供 N 维数组与二维线代而不含多路分解；`L1r0gn/NMFlib@0.1.6` 仅覆盖二维 NMF；GitHub 仓 `walkzzz/torch.mbt`、`erzhuzi259/MoonTensorContract` 分别侧重自动微分与缩并规划，定位互补。

## 预期使用场景
1. **浏览器 Wasm-GC 端侧高维光谱与传感分解**：分析化学或物理工程师在浏览器导入三维荧光 EEM 张量（含 UTF-16 LE BOM 及 `V`/`mV` 单位文件），调用 `parse_tensor_bytes`、`non_negative_parafac` 与 `render_decomposition_svg` 完成端侧组分分解与误差审计。
2. **CLI 批处理与 CI 数值门禁**：数据工程团队通过 `tools/tensorly.cjs` 对多维张量批量执行 `cp`/`tucker`/`tt`/`tt-round` 压缩及 `audit`/`diff` 门禁，借助退出码（`0`/`2`/`3`）与 `--out --exclusive` 原子写入接入自动化流水线。
3. **上游基础库集成**：模型压缩或时空场降阶应用引入 `lixiaolongmao/tensorly`，复用 `tucker_hooi`、`tt_svd`、`tt_round`、免展开 `tt_norm`/`tt_inner` 及 `audit_cp`/`audit_tucker`/`audit_tt` 核验（见 `examples/public_consumer`）。

## 核心功能范围
- N 维 C-order `Tensor::from_array`、`unfold`/`fold`、`mode_dot`/`multi_mode_dot`、`kronecker`、`khatri_rao`、`mttkrp`；
- 纯 MoonBit 线代核：Householder `qr_thin`、QR 预处理单边 Jacobi `svd_thin`、`truncated_svd`、`sym_eigen`、`solve_linear`；
- CP/PARAFAC `parafac_als`（SVD 与确定性初始化、`cp_normalize`）与非负 CP `non_negative_parafac`（HALS，负值 fail-closed）；
- Tucker `hosvd`、正交迭代 `tucker_hooi`、能量定秩 `tucker_energy_ranks` 及 `tucker_to_tensor`；
- Tensor-Train `tt_svd`（秩上限或误差 $\varepsilon$）、核心空间 `tt_round`、免展开 `tt_norm`/`tt_inner`/`tt_add`；
- 严格字节解码 `parse_tensor_bytes`（16 MiB 上限，支持 UTF-8/BOM、UTF-16 LE/BE BOM，拒非法编码与 NUL）及 `.tns`/`.json` 解析；
- 独立审计 `audit_cp`/`audit_tucker`/`audit_tt`（含 6 项篡改负对照测试）与离线 SVG/HTML5 报告、`cmd/` 4 程序、7 夹具、`tools/tensorly.cjs`（11 子命令、34 项 CLI 测试）；
- 独立 NumPy/SciPy 对照 `verification/verify_oracle.py`（核心精度 `< 1e-10`～`< 1e-13`，单位与 UTF-16LE 漂移 `< 1e-15`，三后端一致）及 CI 上游 `verification/verify_tensorly.py`；
- 77 项单元测试（含 6 个 `README.mbt.md` 示例）三后端 `--deny-warn` 全过，`tools/ci-package.py` 拦截 9/9 恶意 ZIP 变异；
- 规范外非目标边界：v0.1.0 不含 GPU/PyTorch 自动微分、十亿级稀疏 CSF 存储核或桌面 GUI；详见 `VALIDATION.md` 与 `SOURCES.md`。

## 移植或参考说明
- 原项目名称：TensorLy
- 原项目链接：https://github.com/tensorly/tensorly
- 原项目许可证：BSD-3-Clause
- 本项目许可证：Apache-2.0（逐字节 OSI 原文，并在 `NOTICE` 保留上游版权声明）

与原项目相比，本项目做了以下简化和重新设计：
- 采用 MoonBit 1.0 `moon.mod`/`moon.pkg`、抽象结构体与 `Result[T, TensorError]` 显式错误处理，非测试代码零 `.unwrap()`/`panic()`/`abort()`/`_ => ()`；
- 剥离 Python 多后端动态分发与 C/LAPACK FFI，纯 MoonBit 实现全部线代与张量分解核，保障三后端一致运行；
- 新增严格字节解码、物理单位缩放不变性校验、独立防篡改审计证书及离线 SVG/HTML5 与 CLI 交付接口；
- 对 GPU、自动微分与分布式扩展明确划为非目标边界并 fail-closed 报错，不静默降级。
