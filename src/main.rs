use lp_solver::mps::{read_mps, MpsProblem};
use lp_solver::{solve_with_options, Options, Status};
use std::error::Error;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

const HELP: &str = "\
Solve a continuous linear program in MPS format.

Usage: lp_solver [OPTIONS] FILE.mps

  --solution PATH         Write original columns, reduced costs and row duals
                          to a new CSV file. Use - for CSV on stdout and the
                          summary on stderr.
  --max-iterations N      Limit simplex iterations
  --primal-tolerance EPS  Set the primal feasibility tolerance
  --dual-tolerance EPS    Set the dual feasibility tolerance
  --no-presolve           Disable algebraic reductions
  --no-scaling            Disable matrix scaling
  -v, --verbose           Print solver diagnostics to stderr
  -h, --help              Show this help

Exit codes: 0 optimal or help, 1 no optimum returned, 2 input or I/O error.";

fn main() -> ExitCode {
    run().unwrap_or_else(|error| {
        eprintln!("lp_solver: {error}");
        ExitCode::from(2)
    })
}

fn run() -> Result<ExitCode, Box<dyn Error>> {
    let mut opts = Options::default();
    let mut input = None;
    let mut export = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(arg) = args.next() {
        let flag = arg.to_string_lossy();
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_ref() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(ExitCode::SUCCESS);
            }
            "-v" | "--verbose" => opts.verbose = true,
            "--no-presolve" => opts.presolve = false,
            "--no-scaling" => opts.scaling = false,
            "--max-iterations" => {
                opts.max_iterations = value()?
                    .to_string_lossy()
                    .parse()
                    .map_err(|_| "expected a nonnegative integer for --max-iterations")?;
            }
            "--primal-tolerance" | "--dual-tolerance" => {
                let tol = value()?
                    .to_string_lossy()
                    .parse::<f64>()
                    .ok()
                    .filter(|t| t.is_finite() && *t > 0.0)
                    .ok_or_else(|| format!("expected a positive finite number for {flag}"))?;
                if flag == "--primal-tolerance" {
                    opts.primal_tolerance = tol;
                } else {
                    opts.dual_tolerance = tol;
                }
            }
            "--solution" if export.is_none() => export = Some(PathBuf::from(value()?)),
            "--solution" => return Err("specify only one --solution destination".into()),
            _ if flag.starts_with('-') => return Err(format!("unknown option {flag}").into()),
            _ if input.is_some() => return Err("expected one MPS file".into()),
            _ => input = Some(PathBuf::from(arg)),
        }
    }

    let problem = read_mps(input.ok_or("missing MPS file. See --help for usage.")?)?;
    let solution = solve_with_options(&problem.model, &opts)?;
    let csv_stdout = export.as_deref() == Some(std::path::Path::new("-"));
    let mut summary: Box<dyn Write> = if csv_stdout {
        Box::new(io::stderr().lock())
    } else {
        Box::new(io::stdout().lock())
    };
    writeln!(summary, "model = {}", problem.name)?;
    writeln!(summary, "status = {:?}", solution.status)?;
    writeln!(summary, "iterations = {}", solution.iterations)?;
    if solution.status != Status::Optimal {
        return Ok(ExitCode::FAILURE);
    }

    let x = problem.original_primal(&solution.primal);
    let sense = if problem.maximize { "max" } else { "min" };
    writeln!(summary, "sense = {sense}")?;
    writeln!(summary, "objective = {:.16e}", problem.evaluate(&x))?;
    writeln!(summary, "max_violation = {:.6e}", problem.max_violation(&x))?;
    if let Some(path) = export {
        let y = problem.original_dual(&solution.dual);
        if csv_stdout {
            write_solution(io::stdout().lock(), &problem, &x, &y)?;
        } else {
            let file = File::create_new(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            write_solution(BufWriter::new(file), &problem, &x, &y)?;
        }
    }
    Ok(ExitCode::SUCCESS)
}

fn write_solution(mut out: impl Write, lp: &MpsProblem, x: &[f64], y: &[f64]) -> io::Result<()> {
    writeln!(out, "kind,name,primal,dual,reduced_cost")?;
    let quoted = |name: &str| name.replace('"', "\"\"");
    for ((name, value), rc) in lp.col_names.iter().zip(x).zip(lp.original_reduced_costs(y)) {
        writeln!(out, "column,\"{}\",{value},,{rc}", quoted(name))?;
    }
    for (name, price) in lp.row_names.iter().zip(y) {
        writeln!(out, "row,\"{}\",,{price},", quoted(name))?;
    }
    out.flush()
}
