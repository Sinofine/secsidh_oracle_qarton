"""Static native-gate counts, composed from the actual action components.

Run: python -m secsidh.resources --output reports/standard-resources.json
Counts include every classical conditional operation, not sampled executions.
No quantum-state simulation, rotation synthesis, depth estimate or Babai frontend.
"""
from collections import Counter
from dataclasses import asdict
from functools import partial
import argparse
import gc
import resource
import json
from pathlib import Path
import time

from qarton.circuit.basic_gates import BasicGate
from .parameters import standard_parameters
from .workspace import _workspace_sizes
from .cofactor import _build_cofactor, workspace_bits as cofactor_bits
from .predicate import _build_good_check, workspace_bits as predicate_bits
from .image import _build_image, workspace_bits as image_bits
from .preparation import (_build_interval_state, _build_selected_phase, _build_zero_phase,
                          workspace_bits as preparation_bits)
from .selection import _build_selection
from .luo_resources import EEAResourceCall, ResourceCircuit, resource_calls


def count(circuit):
    """Integer DAG traversal, cross-checked against Qarton's built-in counters."""
    cache = {}
    def visit(c):
        if id(c) in cache:
            return cache[id(c)]
        if isinstance(c, (EEAResourceCall, ResourceCircuit)):
            result = c.resource_result
            return Counter(result['gates']), Counter(result['classically_conditional'])
        total, conditional = Counter(), Counter()
        for op in c.iterate_operations():
            gate = op.op
            if isinstance(gate, BasicGate):
                child, conditioned = Counter({gate.class_name: 1}), Counter()
            else:
                child, conditioned = visit(gate)
            times = getattr(op, 'iterations', 1)
            for name, value in child.items():
                total[name] += times*value
            selected = child if getattr(op, 'controls', ()) else conditioned
            for name, value in selected.items():
                conditional[name] += times*value
        cache[id(c)] = total, conditional
        return total, conditional
    total, conditional = visit(circuit)
    assert dict(total) == {k:v for k,v in circuit.resources.basic_gate_counts().items() if v}
    assert sum(total.values()) == circuit.resources.worst_case_gate_count()
    return {'gates': dict(total), 'classically_conditional': dict(conditional),
            'qubits': circuit.nbr_qubits(), 'cbits': circuit.nbr_cbits(),
            'unique_subcircuits': len(cache)}


def combine(*terms):
    result = {'gates': Counter(), 'classically_conditional': Counter()}
    for multiplier, item in terms:
        for key in result:
            for gate, value in item[key].items():
                result[key][gate] += multiplier*value
    return {key:dict(value) for key,value in result.items()}


def bare(**gates):
    return {'gates': gates, 'classically_conditional': {}}


def summarize(parameters, output):
    with resource_calls(lambda step, name: print('EEA chunk', step, name,
                         'peak MiB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024, flush=True),
                        cache_dir=Path(output).parent/'luo-count-cache') as calls:
        return _summarize(parameters, output, calls)


def _summarize(parameters, output, calls):
    start = time.monotonic()
    n, rounds = parameters.word_bits, parameters.rounds
    scratch, feedback = _workspace_sizes(parameters)
    degree_bits = max(1, (len(parameters.degrees)-1).bit_length())
    exponent_bits = len(parameters.degrees)*(rounds.bit_length()+1)
    work = n+degree_bits+2+scratch
    report = {
        'status':'building', 'parameters':asdict(parameters),
        'space':{'input_E':exponent_bits,'input_A':n,'work':work,'scratch':scratch,
                 'total_qubits':exponent_bits+n+work,'feedback_cbits':feedback,
                 'acceptance_cbits':2*rounds*(n+1),'total_cbits':feedback+2*rounds*(n+1),
                 'scratch_stage_ends':{'selection':rounds.bit_length()+3,
                     'preparation':n+preparation_bits(parameters),
                     'cofactor':2*n+cofactor_bits(parameters),
                     'predicate':2*n+1+predicate_bits(parameters),
                     'image':2*n+image_bits(parameters)}},
        'components':{},
    }
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    def save():
        report['eea_variants'] = [dict(p=p, inverse=inverse, controlled=controlled, **call.resource_result)
                                  for (p, inverse, controlled), call in calls.items()]
        report['elapsed_seconds'] = time.monotonic()-start
        report['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        output.write_text(json.dumps(report,indent=2)+'\n')
    save()
    from .luo import primitive
    report['primitive_checks'] = {'mul':count(primitive('mul', n, parameters.p))}
    save()
    components = report['components']
    builders = [('cofactor',_build_cofactor),('cofactor_inverse',partial(_build_cofactor,inverse=True)),
                ('predicate',_build_good_check),('image',partial(_build_image,circuit_factory=ResourceCircuit)),
                ('image_inverse',partial(_build_image,inverse=True,circuit_factory=ResourceCircuit)),
                ('interval',_build_interval_state),('interval_inverse',partial(_build_interval_state,inverse=True)),
                ('selected_phase',_build_selected_phase),('selected_phase_inverse',partial(_build_selected_phase,inverse=True)),
                ('zero_phase',_build_zero_phase),('zero_phase_inverse',partial(_build_zero_phase,inverse=True))]
    for name,builder in builders:
        print('Building/counting',name,flush=True)
        t=time.monotonic()
        try:
            circuit=builder(parameters)
            components[name]=count(circuit)
        except (MemoryError, RuntimeError) as error:
            import traceback
            traceback.clear_frames(error.__traceback__)
            gc.collect()
            report['status']='incomplete'
            report['failed_component']=name
            report['error']=type(error).__name__ + ': ' + str(error)
            save()
            raise
        components[name]['build_and_count_seconds']=time.monotonic()-t
        print(name,components[name]['gates'],flush=True)
        save();del circuit;gc.collect()
    common = combine((1,components['cofactor']),(1,components['cofactor_inverse']),
                     (2,components['predicate']),(1,bare(cx=2)))
    preparation = combine((1,common),(2,components['interval']),(1,components['interval_inverse']),
                          (1,components['selected_phase']),(1,components['zero_phase']))
    inverse = combine((1,common),(1,components['interval']),(2,components['interval_inverse']),
                      (1,components['selected_phase_inverse']),(1,components['zero_phase_inverse']))
    components['preparation']=preparation;components['preparation_inverse']=inverse
    selection = bare()
    for iteration in range(rounds):
        circuit=_build_selection(parameters,iteration)
        selection=combine((1,selection),(2,count(circuit)))
        del circuit
        if iteration%50==0: print('Selector',iteration,'/',rounds,flush=True)
    parts = {
        'selection_and_erasure':selection,
        'preparation':combine((2*rounds,preparation),(2*rounds,inverse)),
        'cofactor_outside_preparation':combine((2*rounds,components['cofactor']),(2*rounds,components['cofactor_inverse'])),
        'predicate_outside_preparation':combine((2*rounds,components['predicate'])),
        'image_and_erasure':combine((rounds,components['image']),(rounds,components['image_inverse'])),
        'swap_direction_checks':bare(cx=2*n*rounds,ccx=n*rounds,x=2*rounds,msr=2*rounds*(n+1)),
    }
    report['action_breakdown']=parts
    report['action']=combine(*((1,part) for part in parts.values()))
    report['status']='complete'
    save()
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='reports/standard-resources.json')
    args=parser.parse_args()
    summarize(standard_parameters(),args.output)
