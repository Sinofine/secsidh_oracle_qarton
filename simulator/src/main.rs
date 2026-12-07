mod execute;
mod graph;
mod state;

use graph::{Graph, Tokens};
use state::{Bits, Complex, State};
use std::{collections::BTreeSet, env, fmt::Write, fs, time::Instant};

fn read_bits(t: &mut Tokens<'_>, width: usize) -> Result<Bits, String> {
    let words = (0..width.div_ceil(64))
        .map(|_| t.next())
        .collect::<Result<Vec<u64>, _>>()?;
    if width % 64 != 0 && words.last().unwrap() >> (width % 64) != 0 {
        return Err("Bits outside register width".into());
    }
    Ok(Bits(words))
}
fn run() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 6 {
        return Err("Usage: secsidh-sim GRAPH INPUT OUTPUT SEED MAX_STATES".into());
    }
    let start = Instant::now();
    let graph = Graph::parse(&fs::read_to_string(&args[1]).map_err(|e| e.to_string())?)?;
    let input = fs::read_to_string(&args[2]).map_err(|e| e.to_string())?;
    let mut t = Tokens::new(&input);
    if t.next::<String>()? != "SECSIDH_STATE_1" {
        return Err("Wrong state format".into());
    }
    let nq: usize = t.next()?;
    let nc: usize = t.next()?;
    let count: usize = t.next()?;
    if nq + nc != graph.nodes[graph.root].width {
        return Err("State/circuit width mismatch".into());
    }
    let classical = read_bits(&mut t, nc)?;
    let mut branches = Vec::new();
    let mut seen = BTreeSet::new();
    for _ in 0..count {
        let bits = read_bits(&mut t, nq)?;
        if !seen.insert(bits.clone()) {
            return Err("Duplicate basis state".into());
        }
        let a = Complex {
            re: t.next()?,
            im: t.next()?,
        };
        branches.push((bits, a));
    }
    t.end()?;
    let mut state = State::new(
        branches,
        classical,
        args[4].parse().map_err(|_| "Invalid seed")?,
        args[5].parse().map_err(|_| "Invalid state limit")?,
    )?;
    let load_seconds = start.elapsed().as_secs_f64();
    let start = Instant::now();
    let mut stats = execute::Stats::default();
    execute::execute(
        &graph,
        graph.root,
        &(0..nq + nc).collect::<Vec<_>>(),
        nq,
        &mut state,
        &mut stats,
    )?;
    let execution_seconds = start.elapsed().as_secs_f64();
    let mut output = String::new();
    writeln!(
        output,
        "SECSIDH_RESULT_1 {nq} {nc} {}",
        state.branches.len()
    )
    .unwrap();
    writeln!(
        output,
        "{} {} {} {:.17e} {:.9} {:.9}",
        stats.gates,
        stats.measurements,
        state.peak_states,
        state.discarded_weight,
        load_seconds,
        execution_seconds
    )
    .unwrap();
    for word in &state.classical.0 {
        write!(output, "{word} ").unwrap();
    }
    output.push('\n');
    for (bits, a) in &state.branches {
        for word in &bits.0 {
            write!(output, "{word} ").unwrap();
        }
        writeln!(output, "{:.17e} {:.17e}", a.re, a.im).unwrap();
    }
    fs::write(&args[3], output).map_err(|e| e.to_string())
}
fn main() {
    if let Err(message) = run() {
        eprintln!("secsidh-sim: {message}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reject_cycle_and_bad_wire() {
        assert!(Graph::parse("SECSIDH_DAG_1 1 0 1 1 call 0 0 1 1 0 0").is_err());
        assert!(Graph::parse("SECSIDH_DAG_1 1 0 1 1 x 0 0 1 1 1 0").is_err());
    }
    #[test]
    fn interference_and_wide_measurement() {
        let mut bits = Bits(vec![0; 5]);
        bits.set(299, true);
        let mut state = State::new(
            vec![(bits, Complex { re: 1., im: 0. })],
            Bits(vec![0; 2]),
            7,
            100,
        )
        .unwrap();
        state.hadamard(200).unwrap();
        state.hadamard(200).unwrap();
        assert_eq!(state.branches.len(), 1);
        assert!((state.branches[0].1.re - 1.).abs() < 1e-14);
        state.measure_reset(299, 99).unwrap();
        assert!(state.classical.get(99));
        assert!(!state.branches[0].0.get(299));
    }
}
