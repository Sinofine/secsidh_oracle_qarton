//! Gate execution never calls field arithmetic or action functions.
use crate::{
    graph::{Gate, Graph},
    state::State,
};

#[derive(Default)]
pub struct Stats {
    pub gates: u64,
    pub measurements: u64,
}

pub fn execute(
    graph: &Graph,
    id: usize,
    map: &[usize],
    nq: usize,
    state: &mut State,
    stats: &mut Stats,
) -> Result<(), String> {
    for op in &graph.nodes[id].ops {
        let mut enabled = true;
        for &wire in &op.controls {
            let q = map[wire];
            if q < nq {
                return Err("Classical condition addresses a quantum wire".into());
            }
            enabled &= state.classical.get(q - nq);
        }
        if !enabled {
            continue;
        }
        // Calls need a binding vector; primitive gates use the existing map.
        if let Gate::Call(child) = op.gate {
            let binding: Vec<_> = op.targets.iter().map(|&q| map[q]).collect();
            for _ in 0..op.repetitions {
                execute(graph, child, &binding, nq, state, stats)?;
            }
            continue;
        }
        let quantum_count = if matches!(op.gate, Gate::Measure) {
            1
        } else {
            op.targets.len()
        };
        if op.targets[..quantum_count].iter().any(|&q| map[q] >= nq) {
            return Err("Gate addresses a classical wire".into());
        }
        let wire = |i: usize| map[op.targets[i]];
        for _ in 0..op.repetitions {
            stats.gates += 1;
            match op.gate {
                Gate::X => {
                    let target = wire(op.targets.len() - 1);
                    for (bits, _) in &mut state.branches {
                        if op.targets[..op.targets.len() - 1]
                            .iter()
                            .all(|&q| bits.get(map[q]))
                        {
                            bits.flip(target);
                        }
                    }
                }
                Gate::Swap => {
                    for (bits, _) in &mut state.branches {
                        if bits.get(wire(0)) != bits.get(wire(1)) {
                            bits.flip(wire(0));
                            bits.flip(wire(1));
                        }
                    }
                }
                Gate::H => {
                    state.hadamard(wire(0))?;
                }
                Gate::Phase(angle) => {
                    let (sin, cos) = angle.sin_cos();
                    for (bits, a) in &mut state.branches {
                        if op.targets.iter().all(|&q| bits.get(map[q])) {
                            let re = a.re * cos - a.im * sin;
                            a.im = a.re * sin + a.im * cos;
                            a.re = re;
                        }
                    }
                }
                Gate::Measure => {
                    if wire(1) < nq {
                        return Err("MSR result must be classical".into());
                    }
                    state.measure_reset(wire(0), wire(1) - nq)?;
                    stats.measurements += 1;
                }
                Gate::Call(_) => unreachable!(),
            }
        }
    }
    Ok(())
}
