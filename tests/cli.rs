use std::fs;
use std::process::{Command, Output};

const MAX: &str = "tests/fixtures/max.mps";

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_lp_solver"))
        .args(args)
        .output()
        .unwrap()
}

fn field(text: &str, key: &str) -> f64 {
    text.lines()
        .filter_map(|line| line.split_once(" = "))
        .find(|(k, _)| *k == key)
        .unwrap()
        .1
        .parse()
        .unwrap()
}

#[test]
fn help_and_invalid_arguments() {
    let help = run(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--solution"));
    for args in [
        &[][..],
        &["--unknown"],
        &[MAX, MAX],
        &[MAX, "--solution"],
        &[MAX, "--max-iterations", "-1"],
        &[MAX, "--primal-tolerance", "0"],
        &[MAX, "--dual-tolerance", "NaN"],
        &[".test/missing.mps"],
    ] {
        let output = run(args);
        assert_eq!(output.status.code(), Some(2), "{args:?}");
        assert!(!output.stderr.is_empty());
    }
}

#[test]
fn original_solution_has_maximization_signs_and_no_artificial_columns() {
    let output = run(&[MAX, "--solution", "-"]);
    assert!(output.status.success(), "{output:?}");
    let summary = String::from_utf8(output.stderr).unwrap();
    assert!(summary.contains("status = Optimal"));
    assert!(summary.contains("sense = max"));
    assert_eq!(field(&summary, "objective"), 32.0);
    assert_eq!(field(&summary, "max_violation"), 0.0);
    assert_eq!(
        String::from_utf8(output.stdout).unwrap(),
        "kind,name,primal,dual,reduced_cost\n\
         column,\"product\",5,,0\n\
         column,\"scrap,\"\"A\",0,,-2\n\
         column,\"fixed\",2,,-1\n\
         row,\"limit\",,3,\n"
    );
}

#[test]
fn solution_file_is_separate_and_never_overwritten() {
    let path = std::env::temp_dir().join(format!("lp-solver-{}.csv", std::process::id()));
    let args = [MAX, "--solution", path.to_str().unwrap()];
    let output = run(&args);
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("status = Optimal"));
    assert_eq!(
        fs::read(&path).unwrap(),
        run(&[MAX, "--solution", "-"]).stdout
    );
    fs::write(&path, "existing contents").unwrap();
    assert_eq!(run(&args).status.code(), Some(2));
    assert_eq!(fs::read_to_string(&path).unwrap(), "existing contents");
    fs::remove_file(path).unwrap();
}

#[test]
fn proportional_rows_have_a_feasible_optimum() {
    let output = run(&["tests/fixtures/duplicate.mps"]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let summary = String::from_utf8(output.stdout).unwrap();
    assert!(summary.contains("status = Optimal"));
    assert!((field(&summary, "objective") - 1e9 / 3.0).abs() < 1e-6);
    assert!(field(&summary, "max_violation") < 1e-6);
}

#[test]
fn unbounded_problem_never_exports_a_solution() {
    let output = run(&["tests/fixtures/unbounded.mps", "--solution", "-"]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty());
    let summary = String::from_utf8(output.stderr).unwrap();
    assert!(summary.contains("status = Unbounded"));
    assert!(!summary.contains("objective ="));
}

#[test]
fn iteration_limit_never_exports_a_solution() {
    let output = run(&[
        ".test/afiro.mps",
        "--max-iterations",
        "0",
        "--solution",
        "-",
        "--no-presolve",
        "--no-scaling",
        "--primal-tolerance",
        "1e-7",
        "--dual-tolerance",
        "1e-7",
        "--verbose",
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let summary = String::from_utf8(output.stderr).unwrap();
    assert!(summary.contains("status = IterationLimit"));
    assert_eq!(field(&summary, "iterations"), 0.0);
    assert!(!summary.contains("objective ="));
}

#[test]
fn standgub_is_checked_separately_against_the_explicit_formulation() {
    let objective = |path: &str| {
        let output = run(&[path]);
        assert!(output.status.success(), "{output:?}");
        let summary = String::from_utf8(output.stdout).unwrap();
        assert!(field(&summary, "max_violation") < 1e-7);
        field(&summary, "objective")
    };
    let gub = objective(".test/extra/standgub.mps");
    let explicit = objective(".test/standmps.mps");
    assert!((gub - explicit).abs() < 1e-7);
}
