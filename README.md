# LP Solver

用 Rust 实现 [MAT3007h 项目手册](.doc/mat3007h_Project_Manual.tex)中的稀疏修正对偶单纯形法。命令行读取连续线性规划的 MPS 文件，Rust 库也可直接求解标准形 `min cᵀx + offset`，其中 `Ax = b`、`x ≥ 0`。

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

运行 `cargo run --release --example manual` 可查看强制换基过程。最优解为 `[2.5, 1.5, 0, 0]`，对偶解为 `[-0.5, -1.5]`，目标值为 `-5.5`。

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

| 模块 | 职责 |
| --- | --- |
| [data](src/data.rs) | 保存 CSC 稀疏矩阵和标准形数据，提供可复用的稀疏工作向量 `IndexedVector` |
| [mps](src/mps.rs) | 解析输入，处理变量平移、自由变量拆分和松弛变量，记录还原映射 |
| [presolve](src/presolve.rs) | 反复消去空行、空列、单元素行与强制行，逆序恢复原始和对偶解 |
| [factor](src/factor.rs) | 用 Markowitz 阈值法选主元并做稀疏 LU 分解，按 Gilbert–Peierls 可达集执行 FTRAN/BTRAN。用 ETA 更新基，按更新次数、填充量和舍入误差重分解 |
| [simplex](src/simplex.rs) 与 [pricing](src/simplex/pricing.rs) | 管理工作基和变量界，执行定价、比值检验、换基和循环检测 |
| [certificates](src/simplex/certificates.rs) | 比值检验找不到可靠主元时，在工作模型上验证不可行性分离行或目标下降射线 |
| [lib](src/lib.rs) 与 [residuals](src/residuals.rs) | 调度求解，在还原后的标准形上复核 KKT 条件，报告无界前另检验原始可行性 |

[工作模型](src/simplex/working.rs)使用 2 的幂做行列缩放。计算使用 `f64`，容差作用于工作模型。初始基需要恢复对偶可行性时，求解器在齐次辅助问题中加入 Big-M 约束并强制换基，再移除辅助行、恢复原右端项。这样可以避免用有限的 M 截断原问题的可行域。

对偶单纯形法默认用对偶最陡边法（DSE）选出基行，按 Goldfarb–Reid 公式更新权重，用 Harris 两遍比值检验选入基列。检测到基和变量上下界状态重复时，求解器切换到 Bland 规则。若出现数值失败且仍有迭代预算，求解器会将目标系数置零，重新寻找可行基，再恢复原目标，用 Devex 定价的原始单纯形法继续优化。

## 测试与 Netlib 对照

```sh
cargo test --locked --all-targets
cargo run --release --example netlib -- afiro e226 vtp.base
cargo run --release --example netlib > target/netlib.csv
```

`.test/` 是仓库附带的独立 Netlib 数据集，运行以上测试时需保留该目录。第一条命令运行单元测试、命令行测试和[小型 LP 对照测试](tests/small_lp.rs)。后两条分别检查指定模型和全套模型。批量程序将逐例 CSV 写到标准输出，汇总与诊断写到标准错误。

- 按[测试集说明](.test/README.md)只扫描 `.test/` 顶层 90 个 MPS 文件，去掉扩展名后忽略大小写匹配[参考表](.test/README.netlib)，保留 `vtp.base` 中的点并忽略 DFL001 的脚注 `**`。`extra/standgub.mps` 没有官方目标值，命令行测试单独将其与显式形式 `standmps.mps` 对照。
- `netlib_match` 比较**线性目标**，先查主表，再查 CPLEX(Sparc) 列。两者均未匹配时标记 `historical_delta`，单独统计。例如，E226 的线性目标约为 `-18.751929066`，加上常数 `7.113` 后，命令行报告约 `-11.638929066`。
- `result` 记录求解与验证结果。验证要求状态为 `Optimal`，相对 KKT 残差、原模型最大绝对违反量和目标还原误差均不超过 `1e-7`。相对 KKT 检查涵盖原始可行性、对偶可行性和对偶间隙，对逐项互补性误差不另设绝对上限。目标比较统一使用 `|值 − 参考值| / max(1, |参考值|)`。历史表差异本身不会触发失败。
- 可在 `--example netlib --` 后加 `--oracle reference.csv`，额外核对**含常数的完整目标**。文件前三列为 `stem,status,objective`，字段不加引号。整份文件须覆盖所有待测模型，每个数据行的状态须为 `Optimal`、目标值须有限，模型名须非空且忽略 ASCII 大小写后全表唯一。目标相对误差超过 `1e-7` 会使测试失败。
