//! Compact gate DAG; repeated arithmetic definitions remain shared.
use std::{collections::HashSet, str::FromStr};

pub struct Tokens<'a>(std::str::SplitWhitespace<'a>);
impl<'a> Tokens<'a> {
    pub fn new(s: &'a str) -> Self {
        Self(s.split_whitespace())
    }
    pub fn next<T: FromStr>(&mut self) -> Result<T, String> {
        self.0
            .next()
            .ok_or("Unexpected end of input")?
            .parse()
            .map_err(|_| "Invalid input token".into())
    }
    pub fn end(&mut self) -> Result<(), String> {
        if self.0.next().is_some() {
            Err("Trailing input tokens".into())
        } else {
            Ok(())
        }
    }
}
#[derive(Debug)]
pub enum Gate {
    X,
    Swap,
    H,
    Phase(f64),
    Measure,
    Call(usize),
}
pub struct Op {
    pub gate: Gate,
    pub targets: Vec<usize>,
    pub controls: Vec<usize>,
    pub repetitions: usize,
}
pub struct Node {
    pub width: usize,
    pub ops: Vec<Op>,
}
pub struct Graph {
    pub nodes: Vec<Node>,
    pub root: usize,
}
impl Graph {
    pub fn parse(text: &str) -> Result<Self, String> {
        let mut t = Tokens::new(text);
        if t.next::<String>()? != "SECSIDH_DAG_1" {
            return Err("Wrong graph format".into());
        }
        let count = t.next()?;
        let root = t.next()?;
        let mut nodes = Vec::new();
        for _ in 0..count {
            let width = t.next()?;
            let length = t.next()?;
            let mut ops = Vec::new();
            for _ in 0..length {
                let kind: String = t.next()?;
                let angle: f64 = t.next()?;
                let child: usize = t.next()?;
                let repetitions = t.next()?;
                let nt = t.next()?;
                let targets = (0..nt)
                    .map(|_| t.next())
                    .collect::<Result<Vec<usize>, _>>()?;
                let nc = t.next()?;
                let controls = (0..nc)
                    .map(|_| t.next())
                    .collect::<Result<Vec<usize>, _>>()?;
                if !angle.is_finite() {
                    return Err("Non-finite phase".into());
                }
                let gate = match kind.as_str() {
                    "x" => Gate::X,
                    "swap" => Gate::Swap,
                    "h" => Gate::H,
                    "phase" => Gate::Phase(angle),
                    "msr" => Gate::Measure,
                    "call" => Gate::Call(child),
                    _ => return Err(format!("Unsupported gate {kind}")),
                };
                let arity_ok = match gate {
                    Gate::X => !targets.is_empty(),
                    Gate::Swap | Gate::Measure => targets.len() == 2,
                    Gate::H => targets.len() == 1,
                    _ => true,
                };
                if !arity_ok || targets.iter().chain(&controls).any(|&q| q >= width) {
                    return Err("Invalid gate arity or wire index".into());
                }
                if targets.iter().collect::<HashSet<_>>().len() != targets.len() {
                    return Err("Duplicate targets".into());
                }
                ops.push(Op {
                    gate,
                    targets,
                    controls,
                    repetitions,
                });
            }
            nodes.push(Node { width, ops });
        }
        t.end()?;
        if root >= nodes.len() {
            return Err("Invalid root".into());
        }
        let graph = Self { nodes, root };
        let mut colors = vec![0; graph.nodes.len()];
        for i in 0..graph.nodes.len() {
            graph.validate(i, &mut colors)?;
        }
        Ok(graph)
    }
    fn validate(&self, id: usize, colors: &mut [u8]) -> Result<(), String> {
        if colors[id] == 1 {
            return Err("Cyclic circuit graph".into());
        }
        if colors[id] == 2 {
            return Ok(());
        }
        colors[id] = 1;
        for op in &self.nodes[id].ops {
            if let Gate::Call(child) = op.gate {
                if child >= self.nodes.len() || op.targets.len() != self.nodes[child].width {
                    return Err("Invalid child binding".into());
                }
                self.validate(child, colors)?;
            }
        }
        colors[id] = 2;
        Ok(())
    }
}
