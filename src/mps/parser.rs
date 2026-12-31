//! MPS cards borrow their names from the input buffer. The resulting model
//! owns only distinct names and numerical data.

use super::{Column, Input, Row};
use std::collections::HashMap;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Section {
    #[default]
    Header,
    Sense,
    Objective,
    Rows,
    Columns,
    Rhs,
    Ranges,
    Bounds,
    End,
}

/// An unnamed continuation inherits its preceding vector name. Only the
/// first vector of each kind contributes to the continuous LP.
#[derive(Default)]
struct Selection<'a> {
    first: Option<&'a str>,
    last: &'a str,
}

impl<'a> Selection<'a> {
    fn accepts(&mut self, name: &'a str) -> bool {
        if !name.is_empty() {
            self.last = name;
        }
        *self.first.get_or_insert(self.last) == self.last
    }
}

#[derive(Default)]
struct Reader<'a> {
    input: Input<'a>,
    rows: HashMap<&'a str, usize>,
    cols: HashMap<&'a str, usize>,
    prev_col: Option<&'a str>,
    group: Option<usize>,
    rhs: Selection<'a>,
    ranges: Selection<'a>,
    bounds: Selection<'a>,
    section: Section,
    saw_columns: bool,
}

pub(super) fn parse(text: &str) -> Result<Input<'_>, String> {
    let mut reader = Reader::default();
    for (index, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
        reader
            .line(line)
            .map_err(|e| format!("line {}: {e}", index + 1))?;
        if reader.section == Section::End {
            break;
        }
    }
    if !reader.saw_columns {
        return Err("missing COLUMNS section".into());
    }
    if reader.section != Section::End {
        return Err("missing ENDATA".into());
    }
    Ok(reader.input)
}

impl<'a> Reader<'a> {
    fn line(&mut self, line: &'a str) -> Result<(), String> {
        use Section::*;
        // Strip comments before recognizing headers and fixed-field cards.
        // A dollar sign inside a name (e.g. FORPLAN's "A$   1 1") is data.
        let line = line
            .match_indices('$')
            .find(|&(i, _)| i == 0 || line.as_bytes()[i - 1].is_ascii_whitespace())
            .map_or(line, |(i, _)| &line[..i]);
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with(['*', '$']) {
            return Ok(());
        }
        if self.section == Header {
            let mut words = trimmed.split_whitespace();
            let head = words.next().unwrap();
            match head.to_ascii_uppercase().as_str() {
                "NAME" => {
                    self.input.name = words.next().unwrap_or("");
                    return Ok(());
                }
                "OBJSENSE" => self.section = Sense,
                "OBJNAME" => self.section = Objective,
                "ROWS" => {
                    self.section = Rows;
                    return Ok(());
                }
                _ => return Err(format!("unexpected header {head:?}")),
            }
            // OBJNAME may refer to a fixed-field row with internal spaces.
            let value = trimmed[head.len()..].trim();
            if !value.is_empty() {
                self.header_value(value)?;
            }
            return Ok(());
        }
        if matches!(self.section, Sense | Objective) {
            return self.header_value(trimmed);
        }
        // A column or RHS vector may itself be called RHS, RANGES, etc.
        // Only a standalone keyword opens a section.
        if !trimmed.contains(char::is_whitespace) {
            let next = match trimmed.to_ascii_uppercase().as_str() {
                "COLUMNS" if self.section == Rows => {
                    self.saw_columns = true;
                    Columns
                }
                "RHS" if self.saw_columns => Rhs,
                "RANGES" if self.saw_columns => Ranges,
                "BOUNDS" if self.saw_columns => Bounds,
                "ENDATA" => End,
                _ => {
                    return Err(format!(
                        "unexpected section or incomplete record {trimmed:?}"
                    ))
                }
            };
            if self.group.is_some() {
                return Err("missing 'ENDX' after equality group".into());
            }
            self.section = next;
            return Ok(());
        }

        let fields = fields(line, self.section)?;
        match self.section {
            Rows => {
                let kind = match fields[0].to_ascii_uppercase().as_str() {
                    "N" => b'N',
                    "E" => b'E',
                    "L" => b'L',
                    "G" => b'G',
                    other => return Err(format!("unsupported row type {other:?}")),
                };
                if !matches!(fields[1], "'EGROUP'" | "'ENDX'") {
                    self.add_row(fields[1], kind, 0.0)?;
                }
            }
            Columns => self.column(fields)?,
            Rhs | Ranges => {
                let selection = if self.section == Rhs {
                    &mut self.rhs
                } else {
                    &mut self.ranges
                };
                if selection.accepts(fields[1]) {
                    for (name, value) in pairs(&fields) {
                        let i = self.row_index(name)?;
                        let row = &mut self.input.rows[i];
                        if self.section == Rhs {
                            row.rhs = number(value)?;
                        } else {
                            row.range = Some(number(value)?);
                        }
                    }
                }
            }
            Bounds if self.bounds.accepts(fields[1]) => {
                let [kind, _, name, value, _, _] = fields;
                let j = *self
                    .cols
                    .get(name)
                    .ok_or_else(|| format!("unknown column {name:?}"))?;
                let col = &mut self.input.cols[j];
                match kind.to_ascii_uppercase().as_str() {
                    "LO" => col.lower = Some(number(value)?),
                    "UP" => col.upper = number(value)?,
                    "FX" => {
                        col.upper = number(value)?;
                        col.lower = Some(col.upper);
                    }
                    "FR" => {
                        col.lower = Some(f64::NEG_INFINITY);
                        col.upper = f64::INFINITY;
                    }
                    "MI" => col.lower = Some(f64::NEG_INFINITY),
                    "PL" => col.upper = f64::INFINITY,
                    _ => return Err(format!("unsupported continuous LP bound type {kind:?}")),
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn header_value(&mut self, value: &'a str) -> Result<(), String> {
        if self.section == Section::Sense {
            self.input.maximize = match value.to_ascii_uppercase().as_str() {
                "MIN" | "MINIMIZE" => false,
                "MAX" | "MAXIMIZE" => true,
                _ => return Err(format!("unknown objective sense {value:?}")),
            };
        } else {
            self.input.objective = Some(value);
        }
        self.section = Section::Header;
        Ok(())
    }

    fn add_row(&mut self, name: &'a str, kind: u8, rhs: f64) -> Result<usize, String> {
        let index = self.input.rows.len();
        if self.rows.insert(name, index).is_some() {
            return Err(format!("duplicate row {name:?}"));
        }
        self.input.rows.push(Row {
            name,
            kind,
            rhs,
            range: None,
        });
        Ok(index)
    }

    fn row_index(&self, name: &str) -> Result<usize, String> {
        self.rows
            .get(name)
            .copied()
            .ok_or_else(|| format!("unknown row {name:?}"))
    }

    fn column(&mut self, fields: Fields<'a>) -> Result<(), String> {
        // Netlib's equality GUB syntax. The marker names a new row, supplies
        // its RHS, and contributes a unit entry to each following column
        // until the next marker. The marker itself defines no variable.
        match fields[2] {
            "'EGROUP'" => {
                if fields[1].is_empty() || !fields[4].is_empty() {
                    return Err("invalid 'EGROUP' marker".into());
                }
                self.group = Some(self.add_row(fields[1], b'E', number(fields[3])?)?);
                self.prev_col = None;
                return Ok(());
            }
            "'ENDX'" => {
                if self.group.is_none() || !fields[4].is_empty() {
                    return Err("invalid 'ENDX' marker".into());
                }
                self.group = None;
                self.prev_col = None;
                return Ok(());
            }
            "'MARKER'" | "MARKER" => return Err("integer markers require a MIP solver".into()),
            _ => {}
        }
        let name = if fields[1].is_empty() {
            self.prev_col
                .ok_or("column continuation without a preceding column")?
        } else {
            fields[1]
        };
        self.prev_col = Some(name);
        let j = if let Some(&j) = self.cols.get(name) {
            j
        } else {
            let j = self.input.cols.len();
            self.cols.insert(name, j);
            let mut terms = Vec::new();
            if let Some(i) = self.group {
                terms.push((i, 1.0));
            }
            self.input.cols.push(Column {
                name,
                lower: None,
                upper: f64::INFINITY,
                terms,
            });
            j
        };
        for (row, value) in pairs(&fields) {
            let i = self.row_index(row)?;
            self.input.cols[j].terms.push((i, number(value)?));
        }
        Ok(())
    }
}

type Fields<'a> = [&'a str; 6];

fn pairs<'a>(fields: &Fields<'a>) -> impl Iterator<Item = (&'a str, &'a str)> {
    [(fields[2], fields[3]), (fields[4], fields[5])]
        .into_iter()
        .filter(|(name, _)| !name.is_empty())
}

fn fields(line: &str, section: Section) -> Result<Fields<'_>, String> {
    // Fixed MPS reserves columns 1, 4, 13-14, 23-24, 37-39 and 48-49.
    // Internal spaces in 8-character names are significant (e.g. FORPLAN).
    let bytes = line.as_bytes();
    if line.is_ascii()
        && !line.contains('\t')
        // A free-field second value can extend past column 61. Do not
        // truncate it if the rest of the line looks like a fixed card.
        && line.get(61..72.min(line.len())).is_none_or(|tail| tail.trim().is_empty())
        && [0, 3, 12, 13, 22, 23, 36, 37, 38, 47, 48]
            .iter()
            .all(|&i| bytes.get(i).is_none_or(|&b| b == b' '))
    {
        let spans = [(1, 3), (4, 12), (14, 22), (24, 36), (39, 47), (49, 61)];
        let record = spans.map(|(a, b)| line.get(a..b.min(line.len())).unwrap_or("").trim());
        let [kind, name, row, value, row2, value2] = record;
        let valid = match section {
            Section::Rows => {
                !kind.is_empty() && !name.is_empty() && record[2..].iter().all(|s| s.is_empty())
            }
            Section::Bounds => {
                !kind.is_empty() && !row.is_empty() && row2.is_empty() && value2.is_empty()
            }
            _ => {
                kind.is_empty()
                    && !row.is_empty()
                    && !value.is_empty()
                    && row2.is_empty() == value2.is_empty()
            }
        };
        if valid {
            return Ok(record);
        }
    }

    // Map free-field records into the same six slots. An absent vector name
    // is distinguished by the even number of row/value tokens.
    let mut words = [""; 5];
    let mut n = 0;
    for word in line.split_whitespace() {
        if n == words.len() {
            return Err("too many fields on MPS record".into());
        }
        words[n] = word;
        n += 1;
    }
    let [a, b, c, d, e] = words;
    match section {
        Section::Rows if n == 2 => Ok([a, b, "", "", "", ""]),
        Section::Bounds => {
            // Decode BV's column correctly so the continuous reader can
            // report the unsupported bound, even when a set name is present.
            let no_value = matches!(a.to_ascii_uppercase().as_str(), "FR" | "MI" | "PL" | "BV");
            match n {
                2 if no_value => Ok([a, "", b, "", "", ""]),
                3 if !no_value => Ok([a, "", b, c, "", ""]),
                3 | 4 => Ok([a, b, c, d, "", ""]),
                _ => Err("invalid BOUNDS record".into()),
            }
        }
        Section::Columns | Section::Rhs | Section::Ranges => match n {
            2 | 4 => Ok(["", "", a, b, c, d]),
            3 | 5 => Ok(["", a, b, c, d, e]),
            _ => Err("expected one or two row/value pairs".into()),
        },
        _ => Err("invalid MPS record".into()),
    }
}

fn number(token: &str) -> Result<f64, String> {
    let parsed = token.parse::<f64>().or_else(|e| {
        if token.contains(['D', 'd']) {
            token.replace(['D', 'd'], "E").parse()
        } else if let Some(k) = token.rfind(['+', '-']).filter(|&k| k > 0) {
            // Legacy cards sometimes omit the E before a signed exponent.
            format!("{}E{}", &token[..k], &token[k..]).parse()
        } else {
            Err(e)
        }
    });
    let value = parsed
        .ok()
        .filter(|v| v.is_finite())
        .ok_or_else(|| format!("invalid number {token:?}"))?;
    // Silently rounding a nonzero coefficient to zero can delete a constraint.
    if value == 0.0
        && token
            .trim_start_matches(['+', '-'])
            .split(['E', 'e', 'D', 'd', '+', '-'])
            .next()
            .unwrap()
            .bytes()
            .any(|b| matches!(b, b'1'..=b'9'))
    {
        return Err(format!("number underflow {token:?}"));
    }
    Ok(value)
}
