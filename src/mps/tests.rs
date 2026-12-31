use super::*;
use crate::{presolve::presolve, Status};

#[test]
fn maximize_with_objective_selection_and_recovery() {
    let p = parse_mps(
        "\u{feff}NAME production\nOBJSENSE\n maximize\nOBJNAME SALES\n\
         ROWS\n N OTHER\n N SALES\n L CAP\n G MIN\n E FIX\n\
         COLUMNS $ free-format records\n X OTHER 91 SALES 3\n CAP 1 MIN 1\n Y SALES 2 FIX 1\n\
         RHS\n RHS SALES -7 CAP 5\n MIN 2 FIX -2\n\
         BOUNDS\n LO B X 1\n UP X 10\n FR B Y\nENDATA $ done\n",
    )
    .unwrap();
    assert!(p.maximize);
    assert_eq!(p.name, "production");
    assert_eq!(p.row_names, ["CAP", "MIN", "FIX"]);
    assert_eq!(p.costs, [3.0, 2.0]);
    assert_eq!(p.objective_offset, 7.0);
    assert_eq!(p.model.offset, -10.0);
    assert_eq!(p.model.b, [4.0, 1.0, -2.0, 9.0]);
    assert_eq!(p.model.c, [-3.0, -2.0, 2.0, 0.0, 0.0, 0.0]);
    // Shifted X, split Y, two row slacks, then the upper-bound slack.
    let x = [4.0, 0.0, 2.0, 0.0, 3.0, 5.0];
    let y = [-3.0, 0.0, -2.0, 0.0];
    let residuals = crate::Residuals::compute(&p.model, &x, &y);
    assert_eq!(residuals.equality, 0.0);
    assert_eq!(residuals.dual, 0.0);
    assert_eq!(residuals.gap, 0.0);
    let original_x = p.original_primal(&x);
    let original_y = p.original_dual(&y);
    assert_eq!(original_x, [5.0, -2.0]);
    assert_eq!(original_y, [3.0, 0.0, 2.0]);
    assert_eq!(p.original_reduced_costs(&original_y), [0.0, 0.0]);
    assert_eq!(p.linear_objective(&original_x), 11.0);
    assert_eq!(p.evaluate(&original_x), p.original_objective(-18.0));
    assert_eq!(p.max_violation(&original_x), 0.0);
    assert_eq!(p.max_violation(&[12.0, -5.0]), 7.0);
    assert_eq!(p.max_violation(&[1.0, f64::NAN]), f64::INFINITY);
}

#[test]
fn fixed_fields_keep_spaces_comments_and_legacy_exponents() {
    let card = |name: &str, row: &str, v: &str, row2: &str, w: &str| {
        format!("    {name:<8}  {row:<8}  {v:>12}   {row2:<8}  {w:>12}\n")
    };
    let mut text = String::from(
        "NAME          SPACES\nOBJNAME\n    NET COST\nROWS\n N  GROSS\n N  NET COST\n E  A$   1 1\nCOLUMNS\n",
    );
    text.push_str(&card("X  ONE", "NET COST", "+1.5D+1", "A$   1 1", "-.5-1"));
    text.push_str(&card("", "NET COST", "-1d0", "A$   1 1", "+.15"));
    text.push_str("RHS\n");
    text.push_str(&card("RHS  SET", "A$   1 1", "2.", "NET COST", "7.1"));
    text.push_str("BOUNDS\n UP BND SET   X  ONE              30\nENDATA\n");
    let p = parse_mps(&text).unwrap();
    assert_eq!(p.row_names, ["A$   1 1"]);
    assert_eq!(p.col_names, ["X  ONE"]);
    assert_eq!(p.col_upper, [30.0]);
    assert_eq!(p.costs, [14.0]);
    assert_eq!(p.objective_offset, -7.1);
    assert_eq!(p.row_lower, [2.0]);
    assert!((p.matrix.elements[0] - 0.1).abs() < 1e-16);
}

#[test]
fn free_fields_preserve_long_values_and_tiny_nonzeros() {
    let p = parse_mps(
        "rows\n n obj\n e row\ncolumns\n\
             \x20   col       obj                 1.   row       1.234567890123456e-23\n\
         col obj -1 $ cancel duplicate\nrhs\n row 0d-30\nendata",
    )
    .unwrap();
    assert_eq!(p.costs, [0.0]);
    assert_eq!(p.matrix.elements, [1.234567890123456e-23]);
    assert_eq!(p.model.b, [0.0]);
}

#[test]
fn ranges_and_bounds_use_the_first_set_of_each_kind() {
    let p = parse_mps(
        "ROWS\n N obj\n L a\n G b\n E c\n E d\n E e\n\
         COLUMNS\n x a 1 b 1\n x c 1 d 1\n x e 1\n\
         RHS\n r a 10 b 3\n c 6 d 8\n r2 a 0 b 0\n c 0 d 0\n r e 7\n\
         RANGES\n r1 a -3 b -4\n c 2 d -1\n r2 b 20\n d 50\n r1 e 0\n\
         BOUNDS\n LO b1 x -2\n UP x 7\n FX b2 x 10\n LO x 1\nENDATA",
    )
    .unwrap();
    assert_eq!(p.row_lower, [7.0, 3.0, 6.0, 7.0, 7.0]);
    assert_eq!(p.row_upper, [10.0, 7.0, 8.0, 8.0, 7.0]);
    assert_eq!(p.col_lower, [-2.0]);
    assert_eq!(p.col_upper, [7.0]);
    // One finite column interval and four nondegenerate row intervals.
    assert_eq!(
        p.model.b,
        [12.0, 9.0, 10.0, 10.0, 9.0, 9.0, 3.0, 4.0, 2.0, 1.0]
    );
    assert_eq!(p.max_violation(&[7.0]), 0.0);
    assert_eq!(p.max_violation(&[8.0]), 1.0);
}

#[test]
fn continuous_bounds_and_an_unnamed_rhs() {
    let p = parse_mps(
        "ROWS\n N o\nCOLUMNS\n a o 1\n b o 2\n c o 3\n d o 4\n e o 5\n f o 6\n\
         RHS\n o -3\nBOUNDS\n UP a -2\n MI b\n UP b 8\n FR c\n FX d 5\n LO e -4\n PL e\nENDATA",
    )
    .unwrap();
    let inf = f64::INFINITY;
    assert_eq!(p.col_lower, [-inf, -inf, -inf, 5.0, -4.0, 0.0]);
    assert_eq!(p.col_upper, [-2.0, 8.0, inf, 5.0, inf, inf]);
    assert_eq!(p.model.offset, 17.0);
    assert_eq!(p.model.c, [-1.0, -2.0, 3.0, -3.0, 5.0, 6.0]);
    let x = p.original_primal(&[1.0, 2.0, 0.0, 7.0, 8.0, 9.0]);
    assert_eq!(x, [-3.0, 6.0, -7.0, 5.0, 4.0, 9.0]);
    assert_eq!(p.evaluate(&x), 85.0);
    assert_eq!(p.max_violation(&x), 0.0);
}

#[test]
fn fixed_column_cancellation_does_not_hide_a_real_contradiction() {
    let model = |rhs: &str| {
        parse_mps(&format!(
            "ROWS\n E r\nCOLUMNS\n x r 0.1\nRHS\n r {rhs}\nBOUNDS\n FX x 3\nENDATA"
        ))
        .unwrap()
    };
    let p = model("0.3");
    assert_eq!(p.model.b, [0.0]);
    let reduced = presolve(&p.model, 1e-8).unwrap();
    assert_eq!(reduced.model.m(), 0);
    assert_eq!(p.original_primal(&[]), [3.0]);
    assert_eq!(
        presolve(&model("0.300000000001").model, 1e-8).unwrap_err(),
        Status::Infeasible
    );
    let p = parse_mps("ROWS\n N o\nCOLUMNS\n x o 1\nBOUNDS\n LO x 4\n UP x 3\nENDATA").unwrap();
    assert_eq!(presolve(&p.model, 1e-8).unwrap_err(), Status::Infeasible);
}

#[test]
fn malformed_cards_report_the_location_and_cause() {
    for (card, reason) in [
        (" x unknown 1", "unknown row"),
        (" r 1", "continuation"),
        (" x r NaN", "invalid number"),
        (" x r 1e999", "invalid number"),
        (" x r 1e-999", "underflow"),
        (" x r 1 r 2 r 3", "too many fields"),
        (" k 'MARKER' 'INTORG'", "integer markers"),
        (" x r 1\nBOUNDS\n BV set x", "bound type"),
        (" x r 1\nBOUNDS\n UP set z 4", "unknown column"),
        (" k 'EGROUP' 3", "missing 'ENDX'"),
    ] {
        let err = parse_mps(&format!("ROWS\n E r\nCOLUMNS\n{card}\nENDATA")).unwrap_err();
        assert!(
            err.starts_with("line ") && err.contains(reason),
            "{card}: {err}"
        );
    }
    for bad in [
        "ROWS\n E r\n E r\nCOLUMNS\nENDATA",
        "ROWS\n N o\nENDATA",
        "ROWS\n N o\nCOLUMNS",
        "OBJSENSE maybe\nROWS\nCOLUMNS\nENDATA",
        "OBJNAME r\nROWS\n E r\nCOLUMNS\nENDATA",
        "ROWS\n G r\nCOLUMNS\nRHS\n r 1e308\nRANGES\n r 1e308\nENDATA",
        "ROWS\n N o\nCOLUMNS\n x o 1e308 o 1e308\nENDATA",
    ] {
        assert!(parse_mps(bad).is_err(), "{bad}");
    }
}

#[test]
fn netlib_standgub_expands_equality_groups_without_changing_other_rows() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(".test");
    let expanded = read_mps(dir.join("extra/standgub.mps")).unwrap();
    let base = read_mps(dir.join("standata.mps")).unwrap();
    let explicit = read_mps(dir.join("standmps.mps")).unwrap();
    let m = base.matrix.nrows;
    assert_eq!(expanded.matrix.nrows - m, 108);
    assert_eq!(expanded.col_names, base.col_names);
    assert_eq!(expanded.row_names, explicit.row_names);
    assert_eq!(expanded.row_lower, explicit.row_lower);
    assert_eq!(expanded.row_upper, explicit.row_upper);
    assert_eq!(expanded.col_lower, base.col_lower);
    assert_eq!(expanded.col_upper, base.col_upper);
    assert_eq!(expanded.costs, base.costs);
    // STANDMPS changes one original coefficient (BP15..T3, ZP15T306).
    // Compare its explicit groups only, and all other entries with STANDATA.
    for j in 0..expanded.matrix.ncols {
        let group = explicit.matrix.column(j).filter(|&(i, _)| i >= m);
        assert!(expanded
            .matrix
            .column(j)
            .eq(base.matrix.column(j).chain(group)));
    }
}

#[test]
fn original_and_standard_objectives_preserve_small_terms_under_cancellation() {
    let lp = parse_mps(
        "ROWS\n N obj\nCOLUMNS\n x obj 1e18\n y obj 1\n z obj -1e18\n\
         RHS\n obj -2\nBOUNDS\n FX x 1\n FX y 1\n FX z 1\nENDATA",
    )
    .unwrap();
    let x = lp.original_primal(&[]);
    assert_eq!(lp.linear_objective(&x), 1.0);
    assert_eq!(lp.evaluate(&x), 3.0);
    assert_eq!(lp.model.offset, 3.0);
}
