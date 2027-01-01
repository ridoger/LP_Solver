# LP Solver

用 Rust 实现 [MAT3007H 项目手册](.doc/MAT3007h_Project_Manual.pdf)中的稀疏修正对偶单纯形法。命令行读取连续线性规划的 MPS 文件，Rust 库也可直接求解标准形 `min cᵀx + offset`，其中 `Ax = b`、`x ≥ 0`。

## 构建与运行

需要 Rust 1.90 或更高版本和 Cargo。在仓库根目录运行以下命令。首次构建时 Cargo 会按锁文件获取稀疏 LU 依赖 `xingo-sparse`。

```sh
cargo build --release --locked
./target/release/lp_solver .test/afiro.mps
./target/release/lp_solver --solution target/afiro.csv .test/afiro.mps
./target/release/lp_solver --solution - tests/fixtures/max.mps
```

AFIRO 的最小目标值约为 `-464.753142857`。摘要中的 `objective` 按输入的优化方向计算，包含目标常数。`max_violation` 是原始约束和变量上下界的最大绝对违反量。

仅在得到最优解时导出 CSV。`--solution PATH` 创建新文件，若路径已存在则报错。`--solution -` 将 CSV 写到标准输出，摘要转到标准错误。CSV 表头为 `kind,name,primal,dual,reduced_cost`，`column` 记录原变量值和检验数，`row` 记录原约束的对偶价格。

| 选项 | 用途 |
| --- | --- |
| `-h`、`--help` | 查看命令行帮助 |
| `-v`、`--verbose` | 向标准错误输出阶段、换基和残差等诊断信息 |
| `--max-iterations N` | 设置迭代上限，默认 500000 |
| `--primal-tolerance EPS`、`--dual-tolerance EPS` | 设置原始、对偶可行性容差，默认均为 `1e-8` |
| `--no-presolve`、`--no-scaling` | 分别关闭代数预处理、矩阵缩放 |

退出码 `0` 表示最优或显示帮助，`1` 表示未得到最优解，`2` 表示参数、输入或读写错误。

支持固定列和自由格式 MPS，连续变量界可用 `LO/UP/FX/FR/MI/PL`。默认最小化，取第一条 `N` 记录作为目标行，可用 `OBJSENSE` 和 `OBJNAME` 分别指定优化方向和目标行。目标常数为目标行 RHS 的相反数。`RHS`、`RANGES`、`BOUNDS` 各只读取第一组。整数标记和离散变量界会报错。

## Rust 库与手册例题

[完整示例](examples/manual.rs)求解手册第 1.3 节的 Big-M 例题。按 `(x₁, x₂, s₁, s₂)` 排列各列，通过 `CscMatrix::from_triplets` 传入从零开始的 `(行, 列, 数值)` 三元组，再用 `LpModel::new(a, b, c)` 构造模型。辅助约束由求解器添加和移除。

```text
min  -x₁ - 2x₂
     -x₁ + x₂ + s₁      = -1
      x₁ + x₂      + s₂ =  4
      x₁, x₂, s₁, s₂ ≥ 0
```

运行 `cargo run --release --example manual` 可查看换基过程。与手册相同，第一次强制换基让 `x₂` 入基、人工松弛变量出基。日志中的 Phase I 还包括求解齐次辅助问题的后续换基。原问题最优解为 `[2.5, 1.5, 0, 0]`，对偶解为 `[-0.5, -1.5]`，目标值为 `-5.5`。

读入 MPS 后，`solve` 返回标准形的解。以下代码将其还原到输入文件的变量顺序和目标方向。

```rust
use lp_solver::{mps::read_mps, solve, Status};

fn main() -> Result<(), String> {
    let problem = read_mps(".test/afiro.mps")?;
    let sol = solve(&problem.model)?;
    if sol.status != Status::Optimal {
        return Err(format!("{:?}", sol.status));
    }
    let x = problem.original_primal(&sol.primal);
    let y = problem.original_dual(&sol.dual);
    println!("objective = {}", problem.evaluate(&x));
    println!("reduced costs = {:?}", problem.original_reduced_costs(&y));
    Ok(())
}
```

用 `solve_with_options(&model, &options)` 自定义参数。无效模型或参数返回 `Err`。成功调用后先检查 `sol.status`，只有 `Optimal` 携带解向量和有效目标值。`Infeasible`、`Unbounded`、`IterationLimit`、`NumericalError` 分别表示不可行、无界、达到迭代上限和数值失败。可用 `sol.residuals(&problem.model)` 复核标准形的原始可行性、对偶可行性和对偶间隙。

## 模块与数值方法

手册第 8 节用 C++ 类说明模块分工。为兼容现有库接口和 Cargo 工具链，项目沿用 Rust。求解器通过 `&LpModel` 只读访问输入，由 `Engine` 维护迭代状态。`Workspace` 在首次处理非空工作模型时为四个 `IndexedVector` 按需分配存储，两个阶段和数值重启共用这些缓冲区和迭代预算。

| 模块 | 职责 |
| --- | --- |
| [data](src/data.rs) | 保存 CSC 稀疏矩阵和标准形数据，提供可复用的稀疏工作向量 `IndexedVector` |
| [mps](src/mps.rs) | 解析输入，处理变量平移、自由变量拆分和松弛变量，记录还原映射 |
| [presolve](src/presolve.rs) | 反复消去空行、空列、单元素行与强制行，逆序恢复原始和对偶解 |
| [factor](src/factor.rs) | 调用 `xingo-sparse` 做稀疏 LU 分解，按 Gilbert–Peierls 可达集执行 FTRAN/BTRAN。用 ETA 更新基，按更新次数、填充量和舍入误差重分解 |
| [simplex](src/simplex.rs) 与 [pricing](src/simplex/pricing.rs) | 管理工作基和变量界，执行定价、比值检验、换基和循环检测 |
| [certificates](src/simplex/certificates.rs) | 比值检验找不到可靠主元时，在工作模型上验证不可行性分离行或目标下降射线 |
| [lib](src/lib.rs) 与 [residuals](src/residuals.rs) | 调度求解，在还原后的标准形上复核 KKT 条件，报告无界前另检验原始可行性 |

### 预处理与初始化

单元素行固定 `xₖ` 后，为保持目标 `cᵀx + offset` 不变，执行 `offset += cₖxₖ`。更新其他行的右端时补偿除法和乘加的舍入误差，避免把成比例的等式误判为矛盾。[工作模型](src/simplex/working.rs)将带独立零成本松弛变量的简单上界行转成变量界，默认用 2 的幂缩放行列，计算使用 `f64`。

**齐次 Big-M** 只在工作模型仍有约束行且存在无有限上界的负成本列时启用。Phase I 将原右端和有限上界置零，给初始非基变量之和加上界 `M`，再强制换基。按工作目标系数取 `M = 100 × clamp(‖c_work‖∞, 1, 1000)`，范围为 `[100, 100000]`，仅用于归一化辅助问题中的方向。进入 Phase II 前删去辅助行，恢复原右端和上界。

把有限的 `M` 直接用于原问题会截断无界射线，也可能排除最优点。例如[测试模型](src/simplex/tests.rs)在 `2x + s = 2×10¹⁰`、`x, s ≥ 0` 下最小化 `−x`。按手册第 1.3 节的经验值，`M` 仅为 100 至 1000，而最优 `x = 10¹⁰`。

### 基分解、定价与收尾

- **稀疏 LU** 沿用 `xingo-sparse` 的单元素行列处理策略。后续 Markowitz 搜索在满足列阈值的候选中最小化计数，取消了只查四行或列的限制，达到计数下界仍可提前结束。
- **对偶最陡边法（DSE）** 选出基行，按 Goldfarb–Reid 公式递推权重。对偶定价中重分解时，所有规模的基都刷新全部 DSE 权重。Bland 规则、原始定价和仅确认已可行的终止检查无需刷新。非主元行递推下限 `1e-12` 用于防止舍入产生非正值。真实权重是基逆矩阵的行范数平方，可以小于 1，例如 `B = 2I` 时为 `1/4`。权重下限和目标常数的约定见[手册源码](.doc/mat3007h_Project_Manual.tex)第 6.2、7.1 节。
- **对偶 Harris 检验** 第一遍按上下界方向保留检验数的符号，利用剩余容差计算步长上下限，微小主元也参与限步。第二遍才按稳定性阈值筛选，默认选允许区间内绝对值最大的主元。若基和变量界状态重复，切换到 Bland 规则以避免循环。

找到原始可行基后，默认用 Dantzig 定价的原始单纯形法收尾。工作容差可能掩盖下降方向，因此在判优前按原单位复核受列缩放影响的可疑检验数，必要时继续换基或验证下降射线。仅在数值失败且仍有迭代预算时，才以零目标重启寻找可行基，再恢复原目标，用 Devex 定价继续优化。

## 测试与 Netlib 对照

日常可单独运行[状态回归](tests/regression.rs)和 [Harris 逐步检验](src/simplex/pricing/harris.rs)。前者检查重复等式返回 `Optimal`、缩放后的无界模型返回 `Unbounded`，后者检查换基步长和对偶可行性。

```sh
cargo test --locked --test regression
cargo test --locked --lib simplex::pricing::harris
```

需要扩大验证范围时，可分别运行全套 Rust 测试、指定 Netlib 模型或整个数据集。

```sh
cargo test --locked --all-targets
cargo run --release --example netlib -- afiro e226 vtp.base
cargo run --release --example netlib > target/netlib.csv
```

这三条命令需要仓库附带的 `.test/` 目录。Rust 测试包括单元测试、命令行测试、状态回归和[小型 LP 对照测试](tests/small_lp.rs)。Netlib 程序将逐例 CSV 写到标准输出，汇总与诊断写到标准错误。

- 按[测试集说明](.test/README.md)只扫描 `.test/` 顶层的 MPS 文件，去掉扩展名后忽略大小写匹配[参考表](.test/README.netlib)，保留 `vtp.base` 中的点并忽略 DFL001 的脚注 `**`。`extra/standgub.mps` 没有官方目标值，命令行测试单独将其与显式形式 `standmps.mps` 对照。
- `netlib_match` 比较**线性目标**，先查主表，再查 CPLEX(Sparc) 列。两者均未匹配时标记 `historical_delta`，单独统计。例如，E226 的线性目标约为 `-18.751929066`，加上常数 `7.113` 后，命令行报告约 `-11.638929066`。
- `result` 记录求解与验证结果。验证要求状态为 `Optimal`，相对 KKT 残差、原模型最大绝对违反量和目标还原误差均不超过 `1e-7`。相对 KKT 检查涵盖原始可行性、对偶可行性和对偶间隙，对逐项互补性误差不另设绝对上限。目标比较统一使用 `|值 − 参考值| / max(1, |参考值|)`。历史表差异本身不会触发失败。
- 可在 `--example netlib --` 后加 `--oracle reference.csv`，额外核对**含常数的完整目标**。文件前三列为 `stem,status,objective`，字段不加引号。整份文件须覆盖所有待测模型，每个数据行的状态须为 `Optimal`、目标值须有限，模型名须非空且忽略 ASCII 大小写后全表唯一。目标相对误差超过 `1e-7` 会使测试失败。
