//! Check the bundled Netlib LPs against their published objectives.
use lp_solver::{mps::read_mps, solve, Status};
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

const HELP: &str = "\
Usage: cargo run --release --example netlib -- [--oracle CSV] [STEM ...]

Check all top-level .test/*.mps files, or selected stems such as afiro vtp.base.
The optional CSV must start with stem,status,objective and use unquoted values.
Netlib tables use the linear part. The oracle uses the full objective.
Historical differences are reported separately from solver and oracle failures.
Results go to stdout as CSV. Diagnostics and counts go to stderr.";
const TOL: f64 = 1e-7;
const HEADER: &str = "stem,status,iterations,seconds,tolerance,objective,offset,linear_objective,\
    max_violation,relative_primal,relative_dual,relative_gap,summary_linear,summary_relative_error,\
    cplex_linear,cplex_relative_error,oracle_full,oracle_relative_error,netlib_match,result";

struct Reference {
    summary: f64,
    cplex: Option<f64>,
}

fn references(text: &str) -> Result<BTreeMap<String, Reference>, String> {
    let mut lines = text.lines();
    lines
        .find(|s| s.contains("Optimal Value"))
        .ok_or("missing Netlib summary table")?;
    let mut refs = BTreeMap::new();
    for line in lines
        .by_ref()
        .take_while(|line| !line.contains("BOUND-TYPE TABLE"))
    {
        // STANDGUB ends in "(see NOTES)". Its byte count is not an objective.
        let mut fields = line.trim_end().trim_end_matches('*').split_whitespace();
        let (Some(name), Some(token)) = (fields.next(), fields.next_back()) else {
            continue;
        };
        if let Ok(summary) = token.parse::<f64>() {
            refs.insert(
                name.to_ascii_lowercase(),
                Reference {
                    summary,
                    cplex: None,
                },
            );
        }
    }

    lines
        .find(|s| s.contains("CPLEX(Sparc)"))
        .ok_or("missing Netlib CPLEX table")?;
    for line in lines
        .skip_while(|s| s.trim().is_empty())
        .take_while(|s| !s.trim().is_empty())
    {
        // Columns 1–30 exclude MINOS(MIPS), even if CPLEX(Sparc) is blank.
        let mut fields = line.get(..30).unwrap_or(line).split_whitespace();
        let (Some(name), Some(value)) = (fields.next(), fields.next()) else {
            continue;
        };
        let reference = refs
            .get_mut(&name.to_ascii_lowercase())
            .ok_or_else(|| format!("no summary entry for {name}"))?;
        reference.cplex = Some(
            value
                .parse()
                .map_err(|_| format!("invalid CPLEX value for {name}"))?,
        );
    }
    Ok(refs)
}

fn oracle_values(text: &str) -> Result<BTreeMap<String, f64>, String> {
    let mut lines = text.lines();
    let header = lines.next().unwrap_or_default();
    if !header
        .split(',')
        .take(3)
        .eq(["stem", "status", "objective"])
    {
        return Err("expected oracle CSV header stem,status,objective".into());
    }
    let mut values = BTreeMap::new();
    for (i, line) in lines.enumerate() {
        let mut fields = line.split(',');
        let stem = fields.next().unwrap().to_ascii_lowercase();
        let status = fields.next();
        let objective = fields
            .next()
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| !stem.is_empty() && status == Some("Optimal") && v.is_finite())
            .ok_or_else(|| {
                format!(
                    "expected an optimal finite objective on oracle line {}",
                    i + 2
                )
            })?;
        if values.insert(stem.clone(), objective).is_some() {
            return Err(format!("duplicate oracle entry for {stem}"));
        }
    }
    Ok(values)
}

fn cases() -> Result<BTreeMap<String, PathBuf>, Box<dyn Error>> {
    let mut files = BTreeMap::new();
    for entry in fs::read_dir(".test")? {
        let path = entry?.path();
        if path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mps"))
            && path.is_file()
        {
            let stem = path
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .to_ascii_lowercase();
            if files.insert(stem.clone(), path).is_some() {
                return Err(format!("duplicate MPS stem {stem}").into());
            }
        }
    }
    Ok(files)
}

fn relative(value: f64, reference: f64) -> f64 {
    (value - reference).abs() / reference.abs().max(1.0)
}

#[derive(Default)]
struct Counts {
    verified: usize,
    summary: usize,
    cplex: usize,
    delta: usize,
    oracle: usize,
}

fn check(
    stem: &str,
    path: &Path,
    reference: &Reference,
    oracle: Option<f64>,
    counts: &mut Counts,
) -> Result<(), String> {
    let start = Instant::now();
    let lp = read_mps(path)?;
    let sol = solve(&lp.model)?;
    let elapsed = start.elapsed().as_secs_f64();
    let it = sol.iterations;
    if sol.status != Status::Optimal {
        eprintln!(
            "{stem}: {:?} after {it} iterations ({elapsed:.3}s)",
            sol.status
        );
        let blanks = ",".repeat(HEADER.matches(',').count() - 5);
        println!(
            "{stem},{:?},{it},{elapsed:.6},{TOL:e},{blanks}failed",
            sol.status
        );
        return Ok(());
    }
    let x = lp.original_primal(&sol.primal);
    let linear = lp.linear_objective(&x);
    let offset = lp.objective_offset;
    let objective = linear + offset;
    let violation = lp.max_violation(&x);
    let kkt = sol
        .residuals(&lp.model)
        .ok_or("invalid solution dimensions")?;
    let (p, d, g) = (kkt.relative_primal, kkt.relative_dual, kkt.relative_gap);
    let checks = [
        p,
        d,
        g,
        violation,
        relative(lp.original_objective(sol.objective), objective),
    ];
    let valid = checks.iter().all(|&x| x <= TOL);

    // The published summary omits objective constants (notably in E226).
    let primary = reference.summary;
    let primary_error = relative(linear, primary);
    let cplex_error = reference.cplex.map(|v| relative(linear, v));
    let oracle_error = oracle.map(|v| relative(objective, v));
    let source = if primary_error <= TOL {
        counts.summary += 1;
        "summary"
    } else if cplex_error.is_some_and(|e| e <= TOL) {
        counts.cplex += 1;
        "cplex"
    } else {
        counts.delta += 1;
        eprintln!("{stem}: historical objective difference (summary error {primary_error:.3e})");
        "historical_delta"
    };
    let oracle_ok = oracle_error.is_none_or(|e| e <= TOL);
    if oracle.is_some() && oracle_ok {
        counts.oracle += 1;
    }
    let result = if !valid {
        eprintln!(
            "{stem}: failed KKT, original feasibility or objective recovery check {checks:?}"
        );
        "invalid_solution"
    } else if !oracle_ok {
        eprintln!("{stem}: objective {objective} disagrees with the oracle");
        "oracle_mismatch"
    } else {
        counts.verified += 1;
        "ok"
    };
    let field = |v: Option<f64>| v.map(|x| format!("{x:e}")).unwrap_or_default();
    println!(
        "{stem},Optimal,{it},{elapsed:.6},{TOL:e},{objective},{offset},{linear},{violation:.6e},\
         {p:.6e},{d:.6e},{g:.6e},{primary},{primary_error:.6e},{},{},{},{},{source},{result}",
        field(reference.cplex),
        field(cplex_error),
        field(oracle),
        field(oracle_error)
    );
    Ok(())
}

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let mut oracle = None;
    let mut selected = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(ExitCode::SUCCESS);
            }
            "--oracle" => {
                let path = args.next().ok_or("missing CSV path for --oracle")?;
                oracle = Some(oracle_values(&fs::read_to_string(path)?)?);
            }
            _ if arg.starts_with('-') => return Err(format!("unknown option {arg}").into()),
            _ => selected.push(arg.to_ascii_lowercase()),
        }
    }
    let refs = references(&fs::read_to_string(".test/README.netlib")?)?;
    let mut files = cases()?;
    if selected.is_empty() {
        if files.len() != 90 {
            return Err(
                format!("expected 90 top-level Netlib files, found {}", files.len()).into(),
            );
        }
    } else {
        for stem in &selected {
            if !files.contains_key(stem) {
                return Err(format!("no top-level MPS file for {stem}").into());
            }
        }
        files.retain(|name, _| selected.contains(name));
    }
    let total = files.len();
    let mut counts = Counts::default();
    eprintln!("Tolerance {TOL:e} for relative KKT residuals, absolute MPS violations and \
               |objective - ref| / max(1, |ref|). Netlib uses linear objectives, oracle uses full objectives.");
    println!("{HEADER}");
    for (stem, path) in files {
        let reference = refs
            .get(&stem)
            .ok_or_else(|| format!("no summary objective for {stem}"))?;
        let expected = oracle
            .as_ref()
            .map(|table| {
                table
                    .get(&stem)
                    .copied()
                    .ok_or_else(|| format!("no oracle objective for {stem}"))
            })
            .transpose()?;
        if let Err(error) = check(&stem, &path, reference, expected, &mut counts) {
            eprintln!("{stem}: {error}");
            println!(
                "{stem},Error,{}failed",
                ",".repeat(HEADER.matches(',').count() - 2)
            );
        }
    }
    eprintln!(
        "Checked {total}, passed {}, failed {}. Linear objective matches: summary {}, \
         CPLEX only {}, historical differences {}.",
        counts.verified,
        total - counts.verified,
        counts.summary,
        counts.cplex,
        counts.delta
    );
    if oracle.is_some() {
        eprintln!("Full objective oracle matches: {}/{total}", counts.oracle);
    }
    Ok(if counts.verified == total {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_files_have_named_references() {
        let refs = references(&fs::read_to_string(".test/README.netlib").unwrap()).unwrap();
        let files = cases().unwrap();
        assert_eq!(files.len(), 90);
        assert!(files.keys().all(|stem| refs.contains_key(stem)));
        assert!(!refs.contains_key("standgub"));
        assert!(files.contains_key("vtp.base"));
        assert!(refs["dfl001"].cplex.is_some());
        assert!(refs["25fv47"].cplex.is_none()); // MINOS only
    }

    #[test]
    fn e226_compares_the_linear_part_and_checks_the_full_objective() {
        let refs = references(&fs::read_to_string(".test/README.netlib").unwrap()).unwrap();
        let path = Path::new(".test/e226.mps");
        let offset = read_mps(path).unwrap().objective_offset;
        assert_ne!(offset, 0.0);
        let expected = refs["e226"].summary + offset;
        let mut counts = Counts::default();
        check("e226", path, &refs["e226"], Some(expected), &mut counts).unwrap();
        assert_eq!((counts.summary, counts.oracle, counts.verified), (1, 1, 1));
    }

    #[test]
    fn external_reference_requires_unique_finite_optima() {
        let parse = |rows: &str| oracle_values(&format!("stem,status,objective,extra\r\n{rows}"));
        assert_eq!(parse("A,Optimal,1e2,x").unwrap()["a"], 100.0);
        assert!(parse("a,Optimal,NaN,x").is_err());
        assert!(parse("a,Infeasible,0,x").is_err());
        assert!(parse("A,Optimal,1,x\na,Optimal,2,x").is_err());
    }
}
