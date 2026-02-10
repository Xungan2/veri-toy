use builtin::*;
use builtin_macros::*;
use vstd::*;
use vstd::map::*;

use state_machines_macros::case_on_init;
use state_machines_macros::case_on_next;

use super::{
    common::*,
    concrete_spec::McsLockSpec,
    atomic_queue_spec::AtomicQueueSpec,
};

verus!{

type StateC = McsLockSpec::State;
type StateA = AtomicQueueSpec::State;

pub open spec fn state_trans(s: NodeState) -> AtomicNodeState {
    match s {
        NodeState::Void => AtomicNodeState::Void,
        NodeState::Initialized => AtomicNodeState::Void,
        NodeState::FetchedGlobalTail(_) => AtomicNodeState::Waiting,
        NodeState::BusyLooping => AtomicNodeState::Waiting,
        NodeState::BusyLoopEnd => AtomicNodeState::Waiting,
        NodeState::Locking => AtomicNodeState::Locking,
        NodeState::ReleaseStart => AtomicNodeState::Locking,
        NodeState::NextLooping => AtomicNodeState::Locking,
        NodeState::NextLoopEnd => AtomicNodeState::Locking,
        NodeState::FetchedNodeNext(_) => AtomicNodeState::Locking,
    }
}

pub open spec fn interp(s: StateC) -> StateA {
    StateA {
        cpu_num: s.cpu_num,
        queue: s.rel_queue(),
        node_states: Map::new(
            |cpu: CpuId| valid_cpu(s.cpu_num, cpu),
            |cpu: CpuId| state_trans(s.node_states[cpu]),
        ),
    }
}

proof fn init_refines_init(post: StateC) {
    requires(post.invariant() && StateC::init(post));
    ensures(StateA::init(interp(post)));
    case_on_init!{post, McsLockSpec => {
        initialize(cpu_num) => {
            let new_map = Map::new(
                |cpu: CpuId| valid_cpu(post.cpu_num, cpu),
                |cpu: CpuId| AtomicNodeState::Void,
            );
            assert(interp(post).node_states =~= new_map);

            AtomicQueueSpec::show::initialize(interp(post), cpu_num);
        }
    }}
}

proof fn next_refines_next(pre: StateC, post: StateC) {
    requires({
        &&& pre.invariant()
        &&& post.invariant()
        &&& interp(pre).invariant()
        &&& StateC::next(pre, post)
    });
    ensures(StateA::next(interp(pre), interp(post)));
    case_on_next!{pre, post, McsLockSpec => {

        acquire_start(cpu) => {
            assert_maps_equal!(interp(pre).node_states, interp(post).node_states);
            AtomicQueueSpec::show::no_op(interp(pre), interp(post));
        }

        FAS_global_tail(cpu) => {
            let new_state = AtomicNodeState::Waiting;
            assert_maps_equal!(
                interp(pre).node_states.insert(cpu, new_state), 
                interp(post).node_states,
            );
            assert(interp(pre).queue.push(cpu) =~= interp(post).queue);
            AtomicQueueSpec::show::try_acquire(interp(pre), interp(post), cpu);
        }

        enter_busy_loop(cpu) => {
            assert_maps_equal!(interp(pre).node_states, interp(post).node_states);
            AtomicQueueSpec::show::no_op(interp(pre), interp(post));
        }

        busy_loop_end(cpu) => {
            assert_maps_equal!(interp(pre).node_states, interp(post).node_states);
            AtomicQueueSpec::show::no_op(interp(pre), interp(post));
        }

        acquire_end(cpu) => {
            let new_state = AtomicNodeState::Locking;
            assert_maps_equal!(
                interp(pre).node_states.insert(cpu, new_state), 
                interp(post).node_states,
            );
            AtomicQueueSpec::show::acquire(interp(pre), interp(post), cpu);
        }

        release_start(cpu) => {
            assert_maps_equal!(interp(pre).node_states, interp(post).node_states);
            AtomicQueueSpec::show::no_op(interp(pre), interp(post));
        }

        CAS_global_tail(cpu) => {
            let new_state = AtomicNodeState::Void;
            assert_maps_equal!(
                interp(pre).node_states.insert(cpu, new_state), 
                interp(post).node_states,
            );
            assert(interp(pre).queue.drop_first() =~= interp(post).queue);            AtomicQueueSpec::show::release(interp(pre), interp(post), cpu);
        }

        enter_next_loop(cpu) => {
            assert_maps_equal!(interp(pre).node_states, interp(post).node_states);
            AtomicQueueSpec::show::no_op(interp(pre), interp(post));
        }

        next_loop_end(cpu) => {
            assert_maps_equal!(interp(pre).node_states, interp(post).node_states);
            AtomicQueueSpec::show::no_op(interp(pre), interp(post));
        }

        fetch_node_next(cpu) => {
            assert_maps_equal!(interp(pre).node_states, interp(post).node_states);
            AtomicQueueSpec::show::no_op(interp(pre), interp(post));
        }

        release_end(cpu) => {
            let new_state = AtomicNodeState::Void;
            assert_maps_equal!(
                interp(pre).node_states.insert(cpu, new_state), 
                interp(post).node_states,
            );
            assert(interp(pre).queue.drop_first() =~= interp(post).queue); 
            AtomicQueueSpec::show::release(interp(pre), interp(post), cpu);
        }

    }}
}

}