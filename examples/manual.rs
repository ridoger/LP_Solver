//! MAT3007h, §1.3 — restoring dual feasibility with Big-M.
use lp_solver::{solve_with_options, CscMatrix, LpModel, Options, Status};

fn main() -> Result<(), String> {
    // Columns: x1, x2, s1, s2. The solver adds the Phase I row itself.
    let a = CscMatrix::from_triplets(
        2,
        4,
        [
            (0, 0, -1.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 0, 1.0),
            (1, 1, 1.0),
            (1, 3, 1.0),
        ],
    )?;
    let model = LpModel::new(a, vec![-1.0, 4.0], vec![-1.0, -2.0, 0.0, 0.0])?;
    let options = Options {
        verbose: true,
        ..Options::default()
    };
    let sol = solve_with_options(&model, &options)?;
    if sol.status != Status::Optimal {
        return Err(format!("solver stopped with {:?}", sol.status));
    }
    println!("x = {:?}", sol.primal);
    println!("y = {:?}", sol.dual);
    println!("z = {}", sol.objective);
    Ok(())
}
