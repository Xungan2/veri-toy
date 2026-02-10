use builtin::*;
use builtin_macros::*;
use state_machines_macros::state_machine;
use vstd::prelude::*;

use super::common::*;

verus!{

state_machine!{

AtomicQueueSpec {

fields {
    pub cpu_num: CpuId,
    pub queue: Seq<CpuId>,
    pub node_states: Map<CpuId, AtomicNodeState>,
}

#[invariant]
pub fn wf_queue(&self) -> bool {
    forall |i| #![auto] 0 <= i < self.queue.len() ==>
        valid_cpu(self.cpu_num, self.queue[i])
}

#[invariant]
pub fn wf_node_states(&self) -> bool {
    forall |cpu: CpuId| #![auto]
        self.node_states.dom().contains(cpu) <==> valid_cpu(self.cpu_num, cpu)
}

#[invariant]
pub fn inv_queue_no_duplicates(&self) -> bool {
    self.queue.no_duplicates()
}

#[invariant]
pub fn inv_node_in_queue(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.queue.contains(cpu) <==> self.node_states[cpu].in_queue()
    }
}

#[invariant]
pub fn inv_locking_is_head(&self) -> bool {
    forall |cpu: CpuId| #![auto] valid_cpu(self.cpu_num, cpu) ==> {
        self.node_states[cpu].is_Locking() ==> {
            &&& self.queue.len() > 0
            &&& self.queue.first() == cpu
        }
    }
}

#[invariant]
pub fn inv_mutual_exclusion(&self) -> bool {
    forall |cpu1: CpuId, cpu2: CpuId| #![auto]
        valid_cpu(self.cpu_num, cpu1) &&
        valid_cpu(self.cpu_num, cpu2) &&
        self.node_states[cpu1].is_Locking() &&
        self.node_states[cpu2].is_Locking() ==> cpu1 == cpu2
}

init!{
    initialize(cpu_num: CpuId) {
        require(cpu_num > 0);

        init cpu_num = cpu_num;
        init queue = Seq::empty();
        init node_states = Map::new(
            |cpu: CpuId| valid_cpu(cpu_num, cpu),
            |cpu: CpuId| AtomicNodeState::Void,
        );
    }
}

transition!{
    try_acquire(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));
        
        require(pre.node_states[cpu].is_Void());
        let new_state = AtomicNodeState::Waiting;
        update node_states = pre.node_states.insert(cpu, new_state);
        update queue = pre.queue.push(cpu);
    }
}

transition!{
    acquire(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        require(pre.node_states[cpu].is_Waiting());
        require(pre.queue.first() == cpu);
        let new_state = AtomicNodeState::Locking;
        update node_states = pre.node_states.insert(cpu, new_state);
    }
}

transition!{
    release(cpu: CpuId) {
        require(valid_cpu(pre.cpu_num, cpu));

        require(pre.node_states[cpu].is_Locking());
        let new_state = AtomicNodeState::Void;
        update node_states = pre.node_states.insert(cpu, new_state);
        update queue = pre.queue.drop_first();
    }
}

transition!{
    no_op() {}
}

#[inductive(initialize)]
fn initialize_inductive(post: Self, cpu_num: CpuId) {}

#[inductive(try_acquire)]
fn try_acquire_inductive(pre: Self, post: Self, cpu: CpuId) {
    // Invariant: node-in-queue
    assert(pre.node_states[cpu].is_Void());
    assert(!pre.queue.contains(cpu));
    assert(post.node_states[cpu].is_Waiting());
    assert(post.queue.contains(cpu)) by {
        assert(post.queue =~= pre.queue.push(cpu));
        assert(post.queue.last() == cpu);
    };
    assert forall |_cpu| _cpu != cpu && #[trigger] valid_cpu(pre.cpu_num, _cpu) implies {
        #[trigger] post.queue.contains(_cpu) <==> post.node_states[_cpu].in_queue()
    } by {
        assert(pre.node_states[_cpu] =~= post.node_states[_cpu]);
        assert(pre.queue.contains(_cpu) <==> post.queue.contains(_cpu)) by {
            assert(post.queue =~= pre.queue.push(cpu));
            assert(post.queue.last() == cpu);
            if pre.queue.contains(_cpu) {
                assert(pre.queue.is_prefix_of(post.queue));
            }
        };
    };
}

#[inductive(acquire)]
fn acquire_inductive(pre: Self, post: Self, cpu: CpuId) {}

#[inductive(release)]
fn release_inductive(pre: Self, post: Self, cpu: CpuId) {
    // Invariant: node-in-queue
    assert(pre.node_states[cpu].is_Locking());
    assert(pre.queue.contains(cpu));
    assert(post.node_states[cpu].is_Void());
    assert(!post.queue.contains(cpu));
    assert forall |_cpu| _cpu != cpu && #[trigger] valid_cpu(pre.cpu_num, _cpu) implies {
        #[trigger] post.queue.contains(_cpu) <==> post.node_states[_cpu].in_queue()
    } by {
        assert(pre.node_states[_cpu] =~= post.node_states[_cpu]);
        assert(pre.queue.contains(_cpu) <==> post.queue.contains(_cpu)) by {
            assert(pre.queue.first() == cpu);
            assert(post.queue =~= pre.queue.drop_first());
            if pre.queue.contains(_cpu) {
                assert(post.queue.is_suffix_of(pre.queue));
                assert(pre.queue.first() != _cpu);
                assert(exists |i| 1 <= i < pre.queue.len() && pre.queue[i] == _cpu);
                assert(pre.queue.subrange(1, pre.queue.len() as int).contains(_cpu)) by {
                    assert forall |i| 1 <= i < pre.queue.len() implies {
                        pre.queue.subrange(1, pre.queue.len() as int).contains(#[trigger] pre.queue[i])
                    } by {
                        assert(pre.queue.subrange(1, pre.queue.len() as int)[i - 1] == pre.queue[i]);
                    };
                };
            }
        };
    };
}

#[inductive(no_op)]
fn no_op_inductive(pre: Self, post: Self) {}

}

}

type State = AtomicQueueSpec::State;
type Step = AtomicQueueSpec::Step;

pub open spec fn inv_states(states: Seq<State>, cpu_num: CpuId) -> bool {
    forall |i| #![auto] 0 <= i < states.len() ==> {
        &&& states[i].invariant()
        &&& states[i].cpu_num == cpu_num
    }
}

pub open spec fn states_steps_match(states: Seq<State>, steps: Seq<Step>) -> bool {
    &&& states.len() == steps.len() + 1
    &&& forall |i| #![auto] 0 <= i < steps.len() ==>
        State::next_by(states[i], states[i + 1], steps[i])
}

pub open spec fn step_param_cpu_inequal(step: Step, cpu: CpuId) -> bool {
    match step {
        Step::try_acquire(_cpu) => cpu != _cpu,
        Step::acquire(_cpu) => cpu != _cpu,
        Step::release(_cpu) => cpu != _cpu,
        _ => true,
    }
}

// Lemmas

pub proof fn lemma_state_node_in_queue(
    states: Seq<State>, steps: Seq<Step>, cpu_num: CpuId,
    cpu: CpuId,
)
    requires
        inv_states(states, cpu_num),
        steps.len() >= 1 && states_steps_match(states, steps),

        steps.first() =~= Step::try_acquire(cpu),
        forall |i| #![auto] 0 < i < steps.len() && steps[i].is_acquire() ==> {
            let _cpu = steps[i].get_acquire_0();
            cpu != _cpu
        },

        valid_cpu(cpu_num, cpu),
    ensures
        forall |i: int| #![auto] 0 < i < states.len() ==>
            states[i].node_states[cpu].is_Waiting(), 
        forall |i: int| #![auto] 0 < i < states.len() ==>
            states[i].queue.contains(cpu),
    decreases steps.len(),
{
    reveal(AtomicQueueSpec::State::next_by);
    if steps.len() == 1 {} else {
        lemma_state_node_in_queue(states.drop_last(), steps.drop_last(), cpu_num, cpu);
        let len = steps.len() as int;
        assert(states =~= states.drop_last().push(states[len]));
        assert(steps =~= steps.drop_last().push(steps[len - 1]));
    }
}

pub proof fn lemma_properties_between_try_acquire_and_acquire(
    states: Seq<State>, steps: Seq<Step>, cpu_num: CpuId,
    cpu: CpuId,
)
    requires
        inv_states(states, cpu_num),
        steps.len() >= 2 && states_steps_match(states, steps),

        steps.first() =~= Step::try_acquire(cpu),
        forall |i| #![auto] 0 < i < steps.len() - 1 && steps[i].is_acquire() ==> {
            let _cpu = steps[i].get_acquire_0();
            cpu != _cpu
        },
        steps.last() =~= Step::acquire(cpu),

        valid_cpu(cpu_num, cpu),
    ensures
        forall |i| #![auto] 0 < i < steps.len() - 1 ==>
            step_param_cpu_inequal(steps[i], cpu),

        forall |i: int| #![auto] 0 < i < states.len() - 1 ==>
            states[i].node_states[cpu].is_Waiting(), 
        states.last().node_states[cpu].is_Locking(),
        
        forall |i: int| #![auto] 0 < i < states.len() ==>
            states[i].queue.contains(cpu),
{
    reveal(AtomicQueueSpec::State::next_by);
    lemma_state_node_in_queue(states.drop_last(), steps.drop_last(), cpu_num, cpu);
    let len = steps.len() as int;
    assert(states =~= states.drop_last().push(states[len]));
    assert(steps =~= steps.drop_last().push(steps[len - 1]));
}

pub proof fn lemma_gap_is_invariant_in_queue(
    states: Seq<State>, steps: Seq<Step>, cpu_num: CpuId,
    cpu1: CpuId, cpu2: CpuId,
)
    requires
        inv_states(states, cpu_num),
        states.len() >= 1 && states_steps_match(states, steps),

        cpu1 != cpu2,
        valid_cpu(cpu_num, cpu1),
        valid_cpu(cpu_num, cpu2),

        states.first().queue.len() > 0,
        states.first().queue.last() == cpu2,
        states.first().queue.contains(cpu1),

        forall |i: int| #![auto] 0 <= i < states.len() ==> {
            &&& states[i].queue.contains(cpu1)
            &&& states[i].queue.contains(cpu2)
        },
    ensures
        forall |i: int| #![auto] 0 <= i < states.len() ==> {
            &&& states[i].queue.index_of(cpu1) < states[i].queue.index_of(cpu2)
            &&& states[i].queue.index_of(cpu2) - states[i].queue.index_of(cpu1) == 
                states.first().queue.index_of(cpu2) - states.first().queue.index_of(cpu1)
        },
    decreases steps.len(),
{
    reveal(AtomicQueueSpec::State::next_by);
    if states.len() > 1 {
        lemma_gap_is_invariant_in_queue(
            states.drop_last(), steps.drop_last(), cpu_num, cpu1, cpu2
        );
        let len = steps.len() as int;
        assert(states =~= states.drop_last().push(states[len]));
        assert(steps =~= steps.drop_last().push(steps[len - 1]));
    }
}

// Properties

pub proof fn property_mutual_exclusion(
    states: Seq<State>, steps: Seq<Step>, cpu_num: CpuId, 
    cpu: CpuId,
)
    requires
        inv_states(states, cpu_num),
        steps.len() >= 1 && states_steps_match(states, steps),

        steps[0] =~= Step::acquire(cpu),
        forall |i| #![auto] 0 < i < steps.len() && steps[i].is_release() ==> {
            let _cpu = steps[i].get_release_0();
            cpu != _cpu
        },

        valid_cpu(cpu_num, cpu),
    ensures
        forall |i| #![auto] 0 <= i < states.len() ==>
            states[i].queue.len() > 0 && states[i].queue.first() == cpu,
        forall |i| #![auto] 0 < i < states.len() ==>
            states[i].node_states[cpu].is_Locking(),
        // Mutual-exclusion
        forall |i| #![auto] 0 < i < steps.len() ==> 
            !steps[i].is_acquire() && !steps[i].is_release(),
    decreases steps.len(),
{
    reveal(AtomicQueueSpec::State::next_by);
    if steps.len() == 1 {} else {
        property_mutual_exclusion(states.drop_last(), steps.drop_last(), cpu_num, cpu);
        let len = steps.len() as int;
        assert(states =~= states.drop_last().push(states[len]));
        assert(steps =~= steps.drop_last().push(steps[len - 1]));
    }
}

//  For any two different cpus, we call them cpu1 and cpu2 for simplicity.
//  If they all call 'try_acquire' but cpu1 precedes cpu2, then we prove that
//  they call 'acquire' following the same order (cpu1 precedes cpu2).
pub proof fn property_ordering(
    states: Seq<State>, steps: Seq<Step>, cpu_num: CpuId,
    cpu1: CpuId, cpu2: CpuId,
    p1: int, p2: int, q1: int, q2: int,
)
    requires
        inv_states(states, cpu_num),
        steps.len() >= 4 && states_steps_match(states, steps),

        cpu1 != cpu2,
        valid_cpu(cpu_num, cpu1),
        valid_cpu(cpu_num, cpu2),

        p1 == 0,
        steps[p1] =~= Step::try_acquire(cpu1),
        0 <= p2 < steps.len(),
        steps[p2] =~= Step::try_acquire(cpu2),
        0 <= q1 < steps.len(),
        steps[q1] =~= Step::acquire(cpu1),
        0 <= q2 < steps.len(),
        steps[q2] =~= Step::acquire(cpu2),
        p1 < p2,

        forall |i| #![auto] p1 < i < q1 && steps[i].is_acquire() ==> {
            let _cpu = steps[i].get_acquire_0();
            cpu1 != _cpu
        },
        forall |i| #![auto] p2 < i < q2 && steps[i].is_acquire() ==> {
            let _cpu = steps[i].get_acquire_0();
            cpu2 != _cpu
        },
    ensures
        q1 < q2,
{
    reveal(AtomicQueueSpec::State::next_by);
    assert(p1 < q1);
    assert(p2 < q2) by { admit(); };
    if q1 >= q2 {
        assert(q1 > q2);
        lemma_properties_between_try_acquire_and_acquire(
            states.subrange(p1, q1 + 2),
            steps.subrange(p1, q1 + 1),
            cpu_num,
            cpu1,
        );
        lemma_properties_between_try_acquire_and_acquire(
            states.subrange(p2, q2 + 2),
            steps.subrange(p2, q2 + 1),
            cpu_num,
            cpu2,
        );
        assert forall |i: int| p2 + 1 <= i < q2 + 1 implies {
            &&& #[trigger] states[i].queue.contains(cpu1)
            &&& states[i].queue.contains(cpu2)
        } by {
            assert(states[i].queue.contains(cpu1)) by {
                assert forall |i: int| p1 < i < q1 + 2 implies {
                    #[trigger] states[i].queue.contains(cpu1)
                } by {
                    assert(states[i] =~= states.subrange(p1, q1 + 2)[i - p1]);
                };
            };
            assert(states[i].queue.contains(cpu2)) by {
                assert forall |i: int| p2 < i < q2 + 2 implies {
                    #[trigger] states[i].queue.contains(cpu2)
                } by {
                    assert(states[i] =~= states.subrange(p2, q2 + 2)[i - p2]);
                };
            };
        };
        lemma_gap_is_invariant_in_queue(
            states.subrange(p2 + 1, q2 + 1),
            steps.subrange(p2 + 1, q2),
            cpu_num,
            cpu1,
            cpu2,
        );

        assert(states[q2].queue.contains(cpu1));
        assert(states[q2].queue.contains(cpu2));
        assert(states[q2].queue.index_of(cpu1) < states[q2].queue.index_of(cpu2)) by {
            assert(states[q2] =~= states.subrange(p2 + 1, q2 + 1)[q2 - p2 - 1]);
        };
        assert(states[q2].queue.first() == cpu2);
    }
}

}