use builtin::*;
use builtin_macros::*;
use vstd::*;

use state_machines_macros::case_on_init;
use state_machines_macros::case_on_next;
// use state_machines_macros::case_on_next_strong;

use super::{
    abstract_spec::AbstractSpec,
    atomic_spec::AtomicSpec,
};

verus!{

type StateC = AbstractSpec::State;
type StateA = AtomicSpec::State;

spec fn interp(s: StateC) -> StateA {
    StateA {
        locked: s.locked,
    }
}

proof fn init_refines_init(post: StateC) {
    requires(post.invariant() && StateC::init(post));
    ensures(StateA::init(interp(post)));
    case_on_init!{post, AbstractSpec => {
        initialize() => {
            AtomicSpec::show::initialize(interp(post));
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
    case_on_next!{pre, post, AbstractSpec => {
        
        waiter_enqueue() => {
            AtomicSpec::show::no_op(interp(pre), interp(post));
        }

        lock_hold() => {
            AtomicSpec::show::acquire(interp(pre), interp(post));
        }

        holder_dequeue() => {
            AtomicSpec::show::release(interp(pre), interp(post));
        }

    }}
}

}