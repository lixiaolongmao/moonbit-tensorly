# moonbit-tensorly 项目申报书

## 基本信息
- 项目名称：moonbit-tensorly：纯 MoonBit 多维张量分解与多重线性代数库（模块名 `moonport/tensorly`）
- 参赛者：moonport
- 联系方式：https://github.com/moonport/moonbit-tensorly
- GitHub 仓库链接：https://github.com/moonport/moonbit-tensorly（仓库包含 11 个阶段性有效 commits，覆盖内核、算法、测试、CLI、打包门禁与验证报告，无凑数或空提交）
- 项目方向：MoonBit 科学计算基础库 / 多重线性代数与高维数据降维基础设施
- 是否为移植项目：是（洁净室移植自 Python 经典库 TensorLy，BSD-3-Clause）

## 项目简介
`moonbit-tensorly` 将 TensorLy 的核心多重线性代数与高维张量分解能力以纯 MoonBit 洁净室方式实现，面向科学计算、化学计量学、信号/传感处理、机器学习压缩以及 Web/Wasm-GC 工具开发者。库提供任意阶 N 维稠密张量 `Tensor`、mode 展开/折叠与 mode-n 乘积、纯 MoonBit 高精度 SVD/QR/对称特征值求解器、CP/PARAFAC、非负 CP（HALS）、Tucker（HOSVD/HOOI）、Tensor-Train（TT-SVD 与 TT-Rounding）、严格 fail-closed 字节/文本/JSON 解析、独立数值审计证书以及离线 SVG/HTML5 可视化，零第三方运行时依赖，原生运行于 `js`、`wasm-gc` 与 `native` 三后端。

## 通用性说明
- 本库并非面向单一学科的微工具，而是抽象出可复用的多重线性代数底层原语（`Tensor`、`unfold`/`fold`、`mode_dot`、`multi_mode_dot`、`kronecker`、`khatri_rao`、`mttkrp`、`svd_thin`、`qr_thin`、`sym_eigen`）及三大主流张量因子分解族（CP、Tucker、Tensor-Train），可直接被下游 MoonBit 数值计算库、浏览器端 Wasm-GC 分析工具与 Native/JS CLI 流水线复用。
- 生态查重说明：截至 2026-12-29 检索 `mooncakes.io`（全量 5,021 个包）及 GitHub `language:MoonBit` 仓库，未见多路张量分解（CP/PARAFAC、Tucker HOSVD/HOOI、Tensor-Train TT-SVD）专用包；现有相邻包中 `moonbitstack/moonvec@0.2.7` 聚焦通用 N 维稠密数组与二维线性代数但不提供多路张量分解，`L1r0gn/NMFlib@0.1.6` 仅支持二维矩阵非负分解，GitHub 仓 `walkzzz/torch.mbt` 与 `erzhuzi259/MoonTensorContract` 分别聚焦深度学习自动微分与张量缩并规划，与本库的多重线性因子分解能力互补。

## 预期使用场景
1. **浏览器 Wasm-GC 端侧高维光谱与传感数据分析**：化学计量学或实验物理工程师在浏览器中直接导入三维荧光激发-发射矩阵（EEM，含 Windows 导出的 UTF-16 LE BOM 或 `V`/`mV` 不同量纲文件），调用 `parse_tensor_bytes`、`non_negative_parafac` 与 `render_decomposition_svg` 在本地完成无服务端延迟的组分分解、奇异值碎石图渲染与误差核验。
2. **CLI 批处理与 CI 数值回归审计门禁**：数据工程团队通过 `tools/tensorly.cjs` 对多维传感或模型权重张量执行 `cp`/`tucker`/`tt`/`tt-round` 压缩与 `audit`/`diff` 门禁检查，借助确定性退出码（`0` 通过、`2` 输入/编码/超限错误、`3` 审计或误差阈值未过）与 `--out --exclusive` 原子写入接入自动化流水线。
3. **作为上游基础库被其他 MoonBit 应用集成**：机器学习压缩工具、时空场降阶求解器或可视化应用引入 `moonport/tensorly`，直接复用 `tucker_hooi`、`tt_svd`、`tt_round`、`tt_norm`、`tt_inner`（无需展开稠密张量即可计算范数与内积）以及 `audit_cp`/`audit_tucker`/`audit_tt` 独立核验接口，参考仓内独立消费者 `examples/public_consumer`。

## 核心功能范围
- 通用 N 维 C-order 张量 `Tensor::from_array` 及严格边界/有限值检查，提供 `unfold`/`fold`、`mode_dot`/`multi_mode_dot`、`kronecker`、`khatri_rao`、`mttkrp`；
- 纯 MoonBit 数值线性代数内核：Householder `qr_thin`、QR 预处理单边 Jacobi `svd_thin`、`truncated_svd`、对称特征分解 `sym_eigen` 与列主元线性求解 `solve_linear`；
- CP/PARAFAC 分解 `parafac_als`（SVD 与确定性 SplitMix64 初始化、`cp_normalize`、`cp_to_tensor`）与非负 CP `non_negative_parafac`（HALS 块坐标下降，负值输入 fail-closed 报错）；
- Tucker 分解 `hosvd`、迭代正交优化 `tucker_hooi`、按模态能量占比自动定秩 `tucker_energy_ranks` 及 `tucker_to_tensor`；
- Tensor-Train 分解 `tt_svd`（支持秩上限与相对误差预算 $\varepsilon$）、核心空间 Oseledets `tt_round`、不展开稠密张量的 `tt_norm`/`tt_inner`/`tt_add`；
- 纯 MoonBit 严格字节解码 `decode_text_bytes`/`parse_tensor_bytes`（16 MiB 上限，支持 UTF-8/UTF-8 BOM/UTF-16 LE/BE BOM，拒绝非法 UTF-8、孤立代理项与 NUL），支持 `.tns`（`# UNITS:`、`# SCALE:`、`# ORDER: C|F`、`# FORMAT: dense|coo`）与 `.json`；
- 独立 fail-closed 审计证书 `audit_cp`/`audit_tucker`/`audit_tt` 与模态奇异值谱 `compute_mode_spectra`，含 6 项篡改负对照测试验证伪造误差、非正交因子、核张量扰动与负值入侵均被拒签；
- 零依赖离线 SVG（`render_decomposition_svg`）与 HTML5 审计面板（`render_audit_html`），配套 4 个 `cmd/` 可执行程序、7 个多格式/单位/编码夹具与 `tools/tensorly.cjs`（11 个子命令、34 项 CLI 契约测试）；
- 独立 Python + NumPy/SciPy 数值对照脚本 `verification/verify_oracle.py`（unfold/SVD/HOSVD/HOOI/CP/NCP/TT 精度均 `< 1e-10`～`< 1e-13`，单位与 UTF-16LE 漂移 `< 1e-15`，三后端输出逐字节一致）及 CI 上游 `tensorly` 交叉验证 `verification/verify_tensorly.py`；
- 77 个 MoonBit 单元测试（含 6 个 `README.mbt.md` `mbt check` 示例）在 `js`/`wasm-gc`/`native` 三后端 `--deny-warn` 全通过，打包脚本 `tools/ci-package.py` 通过 9/9 恶意 ZIP 变异拦截；
- 规范外非目标边界：v0.1.0 不包含 GPU/CUDA/PyTorch 自动微分后端、十亿级稀疏 CSF 存储核、分布式集群求解或桌面 GUI；完整精度表、性能基准与数据溯源见 `VALIDATION.md` 与 `SOURCES.md`。

## 移植或参考说明
- 原项目名称：TensorLy
- 原项目链接：https://github.com/tensorly/tensorly
- 原项目许可证：BSD-3-Clause
- 本项目许可证：Apache-2.0（逐字节 OSI 原文，与 BSD-3-Clause 兼容，并在 `NOTICE` 中完整保留上游版权声明）

与原项目相比，本项目做了以下简化和重新设计：
- 采用 MoonBit 1.0 原生包结构（`moon.mod` + `moon.pkg`）、抽象结构体封装与 `Result[T, TensorError]` 显式错误处理，全库非测试代码零 `.unwrap()`/`panic()`/`abort()`/`_ => ()`；
- 去除 Python/NumPy/PyTorch/JAX 多后端动态分发与 C/LAPACK FFI 依赖，纯 MoonBit 从零实现单边 Jacobi SVD、Householder QR 与所有多路分解核，保证 `js`/`wasm-gc`/`native` 三后端确定性一致运行；
- 新增原库不包含的严格字节编码解码器、物理单位缩放不变性校验、独立重构防篡改审计证书以及离线 SVG/HTML5 报告与 `tools/tensorly.cjs` CLI；
- 对 GPU 加速、自动微分层与超大规模稀疏 CSF 核明确划归 v0.1.0 范围之外并保持 fail-closed 报错，不静默降级。
